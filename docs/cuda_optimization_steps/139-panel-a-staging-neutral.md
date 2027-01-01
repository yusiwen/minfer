# 139 · #894 candidate 2 — A-side panel staging: **sectors −33 % on every class, wall flat** (REVERTED, and it falsifies record 136's rule)

> **Result**: the A plane was staged as **raw 40-byte blocks with 8-byte panel loads** instead of the
> per-element scatter into the mma fragment layout (the contract posted on #894). It is bit-exact and it
> **cuts global-load sectors 33 % on every class** — and the wall does not move: a clean 5-round A/B on
> two binaries reads **10 762.0 (baseline) vs 10 742.7 (panel) = 0.9982×**, while instructions rise 12 %.
> That combination **falsifies record 136's "only fewer sectors moves the wall" rule**: the fit there was a
> correlation *across shapes*, and this intervention is the causality test it could not provide.
> **Date**: 2026-12-09. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What was built (and reverted)

Per chunk, the A panel is 64 tokens × 40 B = 2 560 B; the chunk-major plane (record 127) makes it
contiguous. So the staging becomes `MMQ_BIN × 5` 8-byte loads (five per row, consecutive threads on
consecutive segments, rows individually addressable so a short tail is zero-filled), a **raw 40-B-block
shared-memory (smem) tile** (`qar[2][KD][64][40]`, with no separate scale/sum planes: they live at offsets
0 and 36), and a fragment read that indexes the raw block (`row*40 + {4,20} + 4·(lane&3)`, scale
`h2f(u16 at row*40)`, sum at `+36`). Smem: 22 528 B at depth 2 (was 23 552), so four resident blocks still
fit.

## 2. The measurement

**Wall** (two binaries, 5 alternating rounds, medians):

| build | `pp2048` tok/s |
|---|---:|
| baseline (scatter staging) | **10 762.0** (10 693.8 / 10 718.6 / 10 762.0 / 10 776.9 / 10 776.9) |
| panel staging | 10 742.7 (10 617.3 / 10 685.3 / 10 742.7 / 10 875.2 / 10 973.1) |
| ratio | **0.9982×** |

**Counters** (`ncu`, one layer, all seven classes):

| class | sectors before | sectors after | | instructions before | after | |
|---|---:|---:|---:|---:|---:|---:|
| `attn_q` | 20 447 232 | **13 631 488** | **−33 %** | 44 302 336 | 49 829 888 | +12 % |
| `attn_k` / `attn_v` | 10 223 616 | **6 815 744** | **−33 %** | 22 151 168 | 24 914 944 | +12 % |
| `ffn_gate` / `ffn_up` | 30 670 848 | **20 447 232** | **−33 %** | 66 453 504 | 74 744 832 | +12 % |
| `ffn_down` | 30 670 848 | **20 447 232** | **−33 %** | 65 667 072 | 73 444 352 | +12 % |

The A share of the sectors is exactly the 33 % that came off: the A panel was the only thing changed.

## 3. What this settles — and what it breaks

- **Record 136's rule is wrong.** It inferred "time ≈ 40 µs per 1 M sectors ⇒ only fewer sectors moves the
  wall" from a *cross-class correlation* (different shapes, different amounts of work). A 33 % sector cut
  in a controlled intervention moved the wall **zero**, so the shapes confounded the correlation: the wide
  classes both read more sectors *and* do more mma work.
- **The transport is not the binding resource**, in either direction: records 132/133 cut instructions
  (flat), record 135 grew the tile (worse), and this record cut sectors by a third (flat). What remains as
  the candidate is the **shared-memory path**, and the arithmetic points at it: the raw 40-B rows put the
  fragment reads on a **10-word bank stride** (`bank = 10·row + 1 + q`), while the old `MMQ_WS = 9` layout
  was chosen precisely to avoid that. The 2-way conflict pattern would eat a third of the sector win.
- This record therefore also **corrects the #894 contract**: the A panel's transport was not the cost; the
  smem layout the panel forces *was*.

## 4. The next probe this implies (not taken here)

**Pad the raw panel rows to 48 B** (12 words → `bank = 12·row + q`, distinct for the eight rows a warp
touches, i.e. conflict-free) at the cost of 64 × 48 × 2 × KD = 12 288 B instead of 10 240 B. The total is
24 576 B, so four resident blocks still fit (98 304 ≤ 101 376). That is the version of this contract that
keeps the 33 % sector win *and* the conflict-free smem, and it is the only probe left that the counters
justify.

<- [138 · #894 candidate 1: the cluster panel, costed and not taken](./138-cluster-candidate-feasibility.md) · [Index](./index.md)
