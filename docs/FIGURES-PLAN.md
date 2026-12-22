# Figure plan — `docs/CUDA-PREFILL-GEMM-CAMPAIGN.md`

Repo material, **not a published page** (deliberately not in `SUMMARY.md`). Lives here rather than at the repo root because this repo keeps the root to `AGENTS.md` and `README.md`. One row per planned figure, in page-reading order, following
`mdbook-figures`: the shape is the lesson, the claim sentence is written before the drawing and becomes the
`aria-label`, and the number and file name are fixed here rather than at drawing time.

## Numbering

Records number their figures by the record's own number (`39-…svg` → "Figure 39.1"), and the book numbers a
chapter's figures by the chapter number. This page is a **synthesis chapter with no chapter number**, and the
record space (1–139, still growing) is owned by the records — so it owns **150** (`150-<slug>.svg` →
"Figure 150.1"). The number is reserved here so a future record cannot claim it silently; if the book ever
numbers this page, renumber its figures in one commit. The decode synthesis chapter
(`docs/CUDA-DECODE-CAMPAIGN.md`) is the second such page and owns **151** (`151-dcp-<slug>.svg` →
"Figure 151.M").

## The plan

| Fig | File | Pri | Shape | Lesson | What it teaches (the `aria-label` draft) |
|---|---|---|---|---|---|
| 150.1 | `150-cpg-gap-is-one-kernel.svg` | **P0** | **DRAWN** | stacked bar, two bars | L1 | The per-pass wall of both engines split into GEMM / attention / prepass / swiglu / norms: llama's 104.6 ms and our 252 ms differ almost entirely in one segment, the Q8_0 weight GEMM. |
| 150.2 | `150-cpg-three-falsified-levers.svg` | **P0** | **DRAWN** | three rows, lever → outcome | L1 | Three interventions that moved the quantity each model named — instructions −20 %, sectors −33 %, token tile ×2 — and the wall outcome beside each: flat, −0.2 %, −39 %. |
| 150.3 | `150-cpg-tile-bytes-per-output.svg` | **P0** | **DRAWN** | panel diagram + formula strip | L2 | A 64×64 tile costs 37 bytes per output at K = 1024; growing the row axis to 128 gives 27, growing the token axis to 128 gives 28.5 while inflating the activation panel. |
| 150.4 | `150-cpg-sector-straddle.svg` | **P0** | **DRAWN** | byte ruler | L2 | A 34-byte weight block and a 40-byte activation block each straddle a 32-byte sector boundary, and making one chunk's blocks contiguous is what removes the extra request. |
| 150.5 | `150-cpg-occupancy-staircase.svg` | P1 | **DRAWN** | step chart, 3 points | L2 | Resident blocks per SM against measured wall: 1 → 9 539.6, 2 → 10 340.5, 4 → 10 567.2 tok/s, i.e. the second block is worth 8.5 % and the next two 2.2 %. |
| 150.6 | `150-cpg-bank-strides.svg` | **P0** | **DRAWN** | three bank maps | L3 | Eight rows of a warp read at word strides 9, 10 and 12 land on 32 banks as fully spread, 2-way colliding, and fully spread again — which is why WS = 9 existed and why 48-byte rows are the fix. |
| 150.7 | `150-cpg-tile-trade-map.svg` | P1 | **DRAWN** | triangle with measured cells | L2 | The closed trade: a bigger tile lowers bytes per output but raises shared memory and lowers resident blocks — with the measured cells marked (KD 2/4/8, token tile ×2 at 0.61×). |
| 150.8 | `150-cpg-candidate-ladder.svg` | P1 | **DRAWN** | ladder, four rungs | L1 | What is left, cheapest first, with each rung's ceiling and pre-registered bar beside it. |

## Batches (one commit each, in page order)

| Batch | Figures | Sections |
|---|---|---|
| 1 | 150.1 (drawn), 150.2, 150.3 | §1, §3, §4.1 — the problem and its arithmetic |
| 2 | 150.4, 150.5 | §4.2, §4.5 — the two memory-layout lessons |
| 3 | 150.6, 150.7, 150.8 | §4.3/§4.7, §6 — occupancy, the trade, what is left |

Each batch ships with the page editing the include in, the caption line under it, and a `figcheck` run.

## The numbers rule

- **150.1** quotes measured pass-level numbers from record 122. The five named slices do not sum to the
  wall on either engine, so the bar carries a **"rest"** segment computed by subtraction and labelled as
  derived, not measured.
- **150.2** quotes records 133 (instructions −20 %), 139 (sectors −33 %, wall 0.9982×) and 135 (tile ×2,
  0.61×). Each number is read from the record before drawing.
- **150.3, 150.4, 150.5** are **definitions plus arithmetic on stated constants**: 34 B per Q8_0 block,
  40 B per pad40 block, 32 B per sector, 32 banks of 4 B, and K = 1 024 / 1 280 B per token / 1 088 B per
  row. No measurement is claimed.
- **150.6, 150.7** quote the measured walls of records 129/131/135 and the smem values of the kernel
  (`smem(KD)` at 2/4/8). **150.7's `N_t = 128` cell is marked untested** and must stay marked.
- **150.8** quotes the ceilings and bars from the page's §6, which are *policy* (pre-registered), not
  measurements.

## Current state (fill by command, not by memory)

| | count | command |
|---|---:|---|
| planned | 8 | rows in the table above |
| drawn | 8 | `ls docs/figures/150-*.svg 2>/dev/null \| wc -l` |
| pages carrying a campaign figure | 1 | `grep -rl 'figures/150-' docs/ \| wc -l` |
| figures already in the book | 52 | `ls docs/figures/*.svg \| wc -l` |

## Gate note

This repo has `docs/css/figures.css` wired through `additional-css`, but **no `scripts/figcheck.py`** — the
figure rules are not gated in CI. Per `mdbook-figures`, the checker should be copied into `scripts/` and
added to the docs job; until then each batch runs

```
python3 <skill-dir>/scripts/figcheck.py --root . --strict
```

by hand and the rendered page is inspected in at least one dark and one light theme (`mdbook build`, then
look at it — the build stays green through every figure defect).


## The decode campaign figures (151)

`docs/CUDA-DECODE-CAMPAIGN.md` is the second synthesis chapter and owns **151** (`151-dcp-<slug>.svg` → "Figure 151.M"). Both figures quote record [204](./cuda_optimization_steps/204-qwen3-readme-performance.md) (README window) and record [205](./cuda_optimization_steps/205-decode-gate-probe.md) (gate probe).

| Fig | File | Pri | Shape | Lesson | What it teaches (the `aria-label` draft) |
|---|---|---|---|---|---|
| 151.1 | `151-dcp-effective-bandwidth.svg` | **P0** | **DRAWN** | horizontal bars against a roofline | L1 | The four large-shape decode rows sit at 83-92 % of the 273 GB/s roofline; 7B Q5_K_M (70 %) and the three small models (39-60 %) are not DRAM-bound. |
| 151.2 | `151-dcp-gate-probe.svg` | **P0** | **DRAWN** | paired bars, baseline vs probe, parity line | L1 | Lowering only the nt==1 MMVQ shape gates moves the four behind rows 5-13 % toward parity while the two controls move at most 0.8 %; direction-only, not correctness-validated. |

**Numbers rule.** 151.1 derives effective GB/s from record 204's raw offload and decode tok/s (same denominator for both engines; embedding rows are not streamed except tied Qwen3, and the figure says so); 151.2 quotes the baseline/probe medians from record 205 and its controls. Both figures carry the direction-only caveat in their notes; neither claims a landed optimization.

**Current state (decode figures).**

| | count | command |
|---|---:|---|
| planned | 2 | rows in the decode table above |
| drawn | 2 | `ls docs/figures/151-dcp-*.svg 2>/dev/null \| wc -l` |
| pages carrying a decode campaign figure | 1 | `grep -rl 'figures/151-dcp-' docs/ \| wc -l` |
