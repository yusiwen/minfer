# The Q8_0 prefill GEMM campaign — the problem, the principles, and what is left

> **This page is the argument; the `cuda_optimization_steps/` records are the evidence.** It exists because
> the gap below the records is not another measurement: it is a *model* — and three of the models this
> campaign has held were falsified by its own interventions.
>
> Tickets: **[#871](https://github.com/yusiwen/minfer/issues/871)** (umbrella, open) →
> [#882](https://github.com/yusiwen/minfer/issues/882) (closed, premise falsified) →
> **[#894](https://github.com/yusiwen/minfer/issues/894)** (the structural scope, closed — the "no countable
> lever" verdict). Sub-steps that landed:
> [#878](https://github.com/yusiwen/minfer/issues/878) (fusion gating),
> [#884](https://github.com/yusiwen/minfer/issues/884) (device-chosen staging depth).
>
> **Measurement stamp**: every number here is from the records listed in §8, taken on `dgxspark`
> (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), on an idle device where the record says so.
> The cross-GPU matrix in record [186](./cuda_optimization_steps/186-cross-gpu-matrix.md) is the
> separately labelled exception: `nuc11` (x86_64, RTX A2000 sm_86 + RTX 2080 Ti sm_75, driver
> 595.112.07, CUDA 12.8), with llama.cpp aligned to the spark binary build `ca3d5a3e1`.

## 1. Where the gap is

Record [122](./cuda_optimization_steps/122-c4-vs-llama-same-cell.md) compared the engine against llama.cpp
at **our** cell for the first time. The cell was `pp2048`, Qwen3-0.6B Q8_0, hd 128, with llama's
`ca3d5a3e1` build; the runs were interleaved, with same-session `nsys` pairs.

| slice (f16 KV, one pass) | llama.cpp | minfer | |
|---|---:|---:|---|
| attention per layer | 537.6 µs | **499.9 µs** | minfer **1.08× faster** |
| attention per prompt | 15.1 ms (14.4% of its wall) | 14.0 ms (5.6%) | — |
| **Q8_0 prefill GEMM, per launch** | **162.0 µs** | **921.1 µs** | llama 5.69× faster |
| GEMM per prompt (193 launches) | 31.3 ms | 177.8 ms | llama 5.7× |
| quantize prepass | 10.2 ms | 9.8 ms | parity |
| swiglu | 8.8 ms | 9.6 ms | parity |
| norms + rope | 7.5 ms | ~4 ms | minfer ahead |
| **wall** | **104.6 ms** | **252 ms** | llama **2.41×** |

<figure class="book-figure">{{#include figures/150-cpg-gap-is-one-kernel.svg}}</figure>

*Figure 150.1 - one `pp2048` pass on both engines: the bars differ by 147.4 ms, and the GEMM segment alone differs by 146.5 ms.*

The gap is therefore **one kernel family**: `mmq_nt_kernel`, the int8 tensor-core GEMM that reads Q8_0
weights. Everything else on that pass is at parity or better. Record
[123](./cuda_optimization_steps/123-q80-gemm-decomposition.md) split the gap per class (layer 0): minfer
246.8 / 271.9 / 271.9 / 249.1 / 240.6 / 240.6 / 248.4 µs against llama 60.7 / 60.3 / 65.0 / 52.2 / 51.2 /
51.6 / 45.6 — **4.07×–5.44× per launch**, 4.68× per layer.

**What the campaign then bought** (records [126](./cuda_optimization_steps/126-q80-gemm-chunk-major.md),
[127](./cuda_optimization_steps/127-q80-gemm-a-chunk-major.md),
[128](./cuda_optimization_steps/128-q80-gemm-fuse-policy.md),
[129](./cuda_optimization_steps/129-mmq-kd4-occupancy.md),
[131](./cuda_optimization_steps/131-mmq-kd2-four-blocks.md)): on this cell the wall went
**8 448.8 → 10 677.7 tok/s**, **+26.4 %**, all bit-identical. Of that, ≈13 % came from moving fewer bytes
(the two chunk-major planes) and ≈12 % from occupancy (one → two → four resident blocks). The gain is
real, and it is not close to the 4–5×.

## 2. The counter baseline — and why it is not the answer

Record [136](./cuda_optimization_steps/136-prefill-gemm-counter-baseline.md) captured all seven classes in
one `ncu` run (`pp2048`, layer 0, current default `KD=2`):

| class | grid | K | global-load sectors | instructions | µs (ncu-locked) |
|---|---:|---:|---:|---:|---:|
| `attn_q` | 32×32 | 1 024 | 20 447 232 | 44 302 336 | 807.3 |
| `attn_k` | 32×16 | 1 024 | 10 223 616 | 22 151 168 | 444.0 |
| `attn_v` | 32×16 | 1 024 | 10 223 616 | 22 151 168 | 423.5 |
| `attn_o` | 32×16 | 2 048 | 20 447 232 | 43 909 120 | 787.2 |
| `ffn_gate` | 32×48 | 1 024 | 30 670 848 | 66 453 504 | — |
| `ffn_up` | 32×48 | 1 024 | 30 670 848 | 66 453 504 | — |
| `ffn_down` | 32×16 | 3 072 | 30 670 848 | 65 667 072 | — |

Record [137](./cuda_optimization_steps/137-llama-vs-minfer-sectors.md) re-took **llama.cpp's** counters on
the same protocol (same `ncu` flags, same cell, the campaign anchor built locally):

| | llama.cpp `mul_mat_q` | minfer `mmq_nt_kernel` | |
|---|---:|---:|---:|
| sectors, largest class | 4 849 664 | 20 447 232 | **4.22×** |
| sectors, middle class | 2 424 832 | 10 223 616 | **4.22×** |
| instructions, largest class | 20 615 168 | 44 302 336 | 2.15× |
| **instructions per sector** | **4.25** | **2.17** | we are 2× tighter |

So the instruction deficit is **not** a deficit: llama.cpp simply moves four times fewer sectors. The whole
gap is one line: **bytes per output tile**.

## 3. The three models this campaign held, and how each died

| # | model of the bottleneck | the intervention | the measurement | verdict |
|---|---|---|---|---|
| 1 | **instruction stream** ("mma identical, total 2.22×, LSU 3.37×") | 4-byte `cp.async` for the A staging ([132](./cuda_optimization_steps/132-mmq-async-a-negative.md)); an 8-byte A-fragment read ([133](./cuda_optimization_steps/133-mmq-int2-a-negative.md)) | shared-load instructions **−20 %** (7 864 320 → 6 291 456), wall **flat** (0.9979×) | **falsified** — instruction count is not the binding resource |
| 2 | **sector count** ("time ≈ 40 µs per 1 M sectors, so only fewer sectors can help") | stage the A plane as raw 40-byte blocks with 8-byte panel loads ([139](./cuda_optimization_steps/139-panel-a-staging-neutral.md)) | sectors **−33 % on every class** (20 447 232 → 13 631 488, …), wall **0.9982×**, instructions +12 % | **falsified** — the "40 µs per M sectors" fit was a *cross-class correlation*, confounded by the shapes |
| 3 | **tile size** ("halve the `bx` panel re-reads with a 128-token tile") | `BI=128` ([135](./cuda_optimization_steps/135-mmq-bi128-negative.md)) | **0.61×** the wall; sectors on the profiled launch **3× worse**; registers 62 (no spill), occupancy unchanged | **falsified** — it inflates the *activation* panel, which is the larger term |

Record [136](./cuda_optimization_steps/136-prefill-gemm-counter-baseline.md) carries the **erratum** for
model 2: its counts stand, its inference does not. The honest state after these three is:

> **The binding resource of this kernel is not one of the three quantities we can count** (instructions,
> global-load sectors, tile dimensions). Every intervention that moved one of them either did nothing or
> made it worse.

<figure class="book-figure">{{#include figures/150-cpg-three-falsified-levers.svg}}</figure>

*Figure 150.2 - the three interventions, side by side: each moved the quantity its model named, and none of them moved the wall.*

The surviving candidate (argued in §4.4, implied by record 139) is that the kernel is
**latency-bound at its current geometry**. The missing piece is a *validated* model, not another counter.

## 4. The principles

### 4.1 What a GEMM tile costs: arithmetic intensity, in our own units

Take a tile of `M_t` tokens × `N_t` output rows, K along the contraction. One 32-element K-chunk of a
Q8_0 weight costs **34 B per row**; one 32-value chunk of the pad40 activation plane costs **40 B per
token**. For K = 1 024:

- activation panel per token: `K/32 × 40 B = 32 × 40 = 1 280 B`;
- weight panel per output row: `K/32 × 34 B = 32 × 34 = 1 088 B`;
- **bytes per output element** ≈ `1 280 / N_t + 1 088 / M_t`.

| tile (`M_t × N_t`) | A per output | B per output | total |
|---|---:|---:|---:|
| 64 × 64 (ours) | 20 B | 17 B | **37 B** |
| 64 × 128 | 10 B | 17 B | **27 B** (−27 %) |
| 128 × 64 | 20 B | 8.5 B | 28.5 B (−23 %) |

This is the arithmetic behind record 137's 4.22×. **Two different tiles can halve different halves of the
traffic**: growing `N_t` amortises the *activation* panel, growing `M_t` amortises the *weight* panel. Which
half dominates depends on the shape. `ffn_down` (K = 3 072) reads **491 KB of A against 209 KB of B per
block**, so its activation panel is already the larger term. That is exactly why record 135's `M_t → 128`
(which grows the A panel) lost 39 %, while the *untested* direction is `N_t → 128`.

<figure class="book-figure">{{#include figures/150-cpg-tile-bytes-per-output.svg}}</figure>

*Figure 150.3 - why two different tiles halve different halves of the cost: the activation strip is shared by N_t outputs, the weight strip by M_t tokens.*

**Arithmetic intensity** is the reciprocal view: `2·M_t·N_t·K` int8 MACs over those bytes. At
K = 1 024, our 37 B/output means **~17 MAC/B**; llama's 128-row panel shape is closer to 27 B/output, i.e.
~23 MAC/B. On a machine whose balance point (peak MAC/s ÷ peak B/s) is far above both numbers, **both
kernels are memory-side, and the smaller-tile one is more so**. That is the 4.22× in one sentence.

### 4.2 Why the sector granularity matters: 34-byte and 40-byte blocks are sector-hostile

The memory system moves in **32-byte sectors**. A Q8_0 weight block is 34 B and a pad40 activation block is
40 B; neither is a multiple of 32, so **a block cannot be one sector**. Read one block per 32-element chunk
and you pay **two** sectors for 34–40 useful bytes (≈60–80 % efficiency). The second sector's tail belongs
to the *next* row, which a per-row gather cannot use.

That is why the two chunk-major planes (records 126, 127) paid: they did not change the block size; they
made **one chunk's blocks contiguous**, so consecutive rows' blocks share sectors and the request pattern
becomes sequential instead of strided. Measured: **−10.9 % sectors per launch on every class** for the
weight plane, the same for the activation plane, and **+12.9 % wall** in total.

<figure class="book-figure">{{#include figures/150-cpg-sector-straddle.svg}}</figure>

*Figure 150.4 - why the two chunk-major planes paid: the same 64 blocks cost 128 sector requests at a token stride and 80 once a chunk is contiguous.*

Coalescing has the same granularity. A warp that reads 32 consecutive 4-byte words covers 128 B = 4 sectors
in one transaction; a warp that reads 4 bytes per row across 32 rows covers 32 sectors for 128 useful bytes.
The second form is what a per-row gather does; panel-wide loads (llama's `mmq-load-tiles`) avoid it.

### 4.3 Shared memory → occupancy → latency hiding

Our kernel's dynamic shared memory is a closed-form function of the staging depth `KD` and the tile:

```
smem(KD) = 2·KD·(M_t·WS + N_t·WS)·4      // A and B tiles, double-buffered, WS words per row
         + 2·KD·M_t·4·5                 // A scales/sums (four planes, see the source)
```

with `WS = 9` words (8 payload + one bank-conflict padding word). Measured values: **94 208 B** at KD=8,
**47 104 B** at KD=4, **23 552 B** at KD=2. The device's opt-in cap is **101 376 B per block**, so with
`101 376 / smem(KD)` resident blocks:

| KD | smem | blocks/SM | warps/SM (8 warps/block) | measured wall |
|---:|---:|---:|---:|---:|
| 8 | 94 208 B | 1 | 8 | 9 539.6 tok/s |
| 4 | 47 104 B | 2 | 16 | 10 340.5 |
| 2 | 23 552 B | 4 | 32 | 10 567.2 |

Why more blocks is worth up to 8.5 %: staging a tile means issuing global loads and then *waiting* for
them. A warp can only wait; a **different warp** can issue. With one block per SM there are 8 warps to hide
a ~500-cycle global latency; with four there are 32. Little's law in its practical form says the bytes in
flight needed to cover latency `L` at bandwidth `B` is `L·B`. With a fixed per-block staging size, more
resident blocks is the only way to keep that many bytes in flight.

<figure class="book-figure">{{#include figures/150-cpg-occupancy-staircase.svg}}</figure>

*Figure 150.5 - the measured curve: one, two and four resident blocks against the campaign's starting wall, with the first extra block worth 8.5% and the next two 2.2%.*

The cap is why `KD=16` is *infeasible* rather than merely slow (record
[124](./cuda_optimization_steps/124-q80-gemm-staging-depth.md): 188 416 B > 101 376 B), and why the
device-chosen KD exists at all (record [130](./cuda_optimization_steps/130-mmq-kd-runtime-selection.md)):
the best depth is a function of the device's cap and SM count, so the build asks the device at init.

### 4.4 Latency-bound vs throughput-bound: the diagnosis, and our numbers

- **Throughput-bound** shows `Memory Throughput` or `Compute (SM) Throughput` near 100 %, high achieved
  occupancy, and stalls that shrink when traffic shrinks.
- **Latency-bound** shows *low* achieved occupancy relative to theoretical, most issue cycles spent
  stalled, and **no response to traffic reduction**.

Our profile (`ffn_down`, `KD=2`, record 131 and 133):

| metric | value |
|---|---:|
| Memory throughput | 76.9 % |
| Compute (SM) throughput | 27.5 % |
| Active warps per scheduler | **3.88** of 12 |
| Eligible warps per scheduler | 0.19 |
| Warp cycles per issued instruction | 28.67 |
| Stall: **L1TEX scoreboard** | **49.4 %** of the issue cycles |
| Stall: MIO (shared-memory queue) | 31.6 % |
| Stall: barrier | 12.3 % |
| Stall: LG throttle | 9.6 % |

Two readings follow, and they are the heart of this page:

1. **"Memory throughput 76.9 %" is not DRAM saturation.** It is the L1TEX/L2 path's utilization
   *while only 3.88 warps of 12 are resident and 0.19 are eligible*. The queue is busy because so few
   warps feed it slowly, not because the DRAM is out of bandwidth.
2. **A 33 % sector cut with a flat wall is the signature of latency** (record 139). If the kernel were
   bandwidth-bound, the sectors would have translated directly into time; if it were instruction-bound,
   the −20 % shared-load cut would have too (record 133). Neither did.

The consequence for the whole campaign: **cutting work is not the lever; adding concurrency or shortening
the wait is.** That is why occupancy (records 129, 131) is the only intervention with a repeatable win, and
why the two transport interventions were flat.

### 4.5 Bank conflicts: the 32-bank arithmetic

Shared memory is **32 banks × 4 bytes**. A warp's 32 lanes service in one cycle if their addresses hit
distinct banks; a conflict serialises. For the mma fragment reads, a warp touches **eight rows** at once
(`lane >> 2` selects the row, `lane & 3` the word), so the row *stride* decides the pattern:

| layout | stride | bank of lane `(row, q)` | distinct for 8 rows? |
|---|---:|---|---|
| `MMQ_WS = 9` words (current fragment layout) | 36 B | `(9·row + q) mod 32` | **yes** — 9 is odd and coprime with 32 |
| raw 40-byte blocks (record 139) | 40 B | `(10·row + 1 + q) mod 32` | **no** — `10·row` collides for rows 0 and 4, 1 and 5, … |
| 48-byte padded rows (the untested probe) | 48 B | `(12·row + 1 + q) mod 32` | **yes** — `12·row` covers 0,12,24,4,16,28,8,20 for rows 0–7 |

So `WS = 9` is not arbitrary: it is the smallest odd stride that keeps eight rows on distinct banks. Record
139's raw panel kept the payload's 40-byte stride and thereby **reintroduced a 2-way conflict** exactly where
the old layout avoided it. That is the most likely reason its 33 % sector win did not reach the wall.

<figure class="book-figure">{{#include figures/150-cpg-bank-strides.svg}}</figure>

*Figure 150.6 - the same warp access at the three strides: 3, 10 and 0 colliding banks, which is why WS = 9 existed, why the raw 40-byte panel is suspect, and why 48-byte rows are the probe.*

### 4.6 The tensor math is not the problem

Both engines issue **1 572 864** mma instructions for the same launch (record 123) — the arithmetic is
identical. Compute throughput sits at 27.5 %, so the tensor pipes are idle most of the time. This is worth
stating plainly because it rules out the most common intuition ("our GEMM is slower because our math is
slower"): *the math is the same; the feed is not.*

### 4.7 The triangle: tile size ↔ smem ↔ occupancy

Putting §4.1 and §4.3 together gives the trade that every probe has bumped into:

```
bigger tile  →  fewer bytes per output (§4.1)  but  more smem (§4.3)  →  fewer resident blocks  →  worse latency hiding
```

Worked examples from this campaign:

| change | bytes/output | smem | blocks/SM | measured |
|---|---|---|---|---|
| baseline (64×64, KD=2) | 37 B | 23 552 B | 4 | 10 567 tok/s |
| `M_t=128` (record 135) | 28.5 B | 37 888 B | 2 (16 warps) | **0.61×** |
| `KD=4` (record 129) | 37 B | 47 104 B | 2 | 1.085× |
| `KD=8` (record 129) | 37 B | 94 208 B | 1 | 0.925× |
| `N_t=128` (untested) | 27 B | ~32 768 B | 3 | — |

<figure class="book-figure">{{#include figures/150-cpg-tile-trade-map.svg}}</figure>

*Figure 150.7 - the three tile choices on the two axes that matter: bytes per output against the activation panel each block must read. The untested row-axis tile is the only point that improves one without paying on the other.*

The one cell that has never been measured is the last: growing the **row** axis, which amortises the
*activation* panel and costs less smem than growing the token axis (B's tile is `2·KD·N_t·WS`, but the A
tile stays at `M_t=64`). It is the cell the arithmetic favours and the one record 135 accidentally argued
against by testing the *other* axis.

### 4.8 What llama.cpp does with these principles

- **Tile**: 128 output rows per block (`mul_mat_q<8,128>`), i.e. the amortise-the-activation-panel direction
  of §4.1.
- **Staging**: panel-wide loads (`mmq-load-tiles.cuh`): whole 32-element blocks per lane group, coalesced,
  instead of a per-row gather. That is the §4.2 arithmetic.
- **Schedule**: per-arch tile/occupancy configuration tables (`mmq-config-*.cuh`), chosen at runtime. That is
  the same "ask the device" idea minfer adopted in record 130, but with the tile *and* the occupancy target
  as the knobs, not just the staging depth.

Its own structure, numerics and SASS census are in
[LLAMA-CPP-MMQ-ANALYSIS.md](./LLAMA-CPP-MMQ-ANALYSIS.md); note that its §9–§10 contrast refers to minfer's
**raw K-quant** kernel (`mmq_raw_wide_nt_kernel`), not to the Q8_0 kernel this page is about.

### 4.9 The block geometry is a hard constraint on transport, not a detail

The raw-panel kernel wins on q4_K/q6_K because their **144-byte super-block is 16-byte aligned and 16-byte
granular**: a super-block moves wholesale through `cp.async`, and a fragment is a `uint32` read. Q8_0's block is
**34 bytes with the payload at offset 2**: `34·j` is 2-mod-4 for odd `j`, so no `cp.async` size is legal for
half the rows. A 32-bit shared-memory read at `2 + 4w` is also illegal, forcing two 16-bit loads and a shift in
the hot loop. Record [147](./cuda_optimization_steps/147-q80-raw-arm-geometry.md) implemented that arm anyway:
correct (parity green) and **2× slower**, unchanged by occupancy. The only aligned transport left is the whole
chunk-major panel, which record [143](./cuda_optimization_steps/143-loop-b-async-verdict.md) already measured as
neutral. The padded-plane alternative costs +20–41 % weight bytes.

The lesson generalises: a layout change is only worth its bytes if it makes the **transport** cheaper, and the
transport's unit is the alignment the block already has.

## 5. Why each intervention failed, read through the model

| intervention | what the model predicted | what happened | the model's explanation |
|---|---|---|---|
| 4-byte `cp.async` (132) | fewer instructions on the load path → faster | flat | it also *added* MIO-queue pressure (4-B copies per word) — the very resource 31.6 % stalled |
| int2 fragment read (133) | 20 % fewer shared loads → faster | flat | the stall is *bandwidth* through the same queue, not issue count |
| chunk-major planes (126, 127) | fewer sectors **and** sequential requests → faster | **+12.9 %** | both effects point the same way: fewer *and* better-shaped requests |
| `BI=128` (135) | half the `bx` re-reads → faster | 0.61× | it grew the activation panel (§4.1's `M_t` column), which already dominates long-K shapes |
| panel staging (139) | −33 % sectors → faster | flat | the sector win was real but the layout it forced reintroduced bank conflicts (§4.5) and left the latency structure untouched |

The pattern: **only the intervention that improved the request *shape*** (contiguity) moved the wall; the
ones that changed a *count* did not.

## 6. Where the gap stands — **1.19× faster than llama on current master** (1.04× at the end of the rewrite project)

**Current status (2026-12-17, master `8a3577f`).** A fresh CUDA build (SHA-256 `31001e19…`, byte-identical to
the `#1017` validation binary) was measured against llama.cpp build
`ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc` in a strict alternating same-session `pp2048` run on
Qwen3-0.6B Q8_0: **minfer 27 491.5 tok/s** (median of 5 rounds, range
27 388.1–27 763.4) against **llama.cpp 23 053.3 tok/s** (5 rounds, range 22 965.0–23 172.7) → **minfer is
1.193× faster (+19.3 %)**. No Q8_0 prefill kernel change landed after #1006; the `nsys` kernel census for this
build matches record 181's skip-f32 set — 110 `rms_norm_quant_swz_nw`, 54 `swiglu_quant_swz_nw`, 56
`fa_prefill_kv<…, Q8OUT=true, SKIP_F32=true>`, and 0 standalone `quantize_q8_0_a_swz`. Protocol:
`minfer bench -p 2048 -n 8 -r 3 --n-ctx 4096` against
`llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`, five strict alternating rounds, idle `dgxspark`.

The candidates this section used to carry are all closed — the list is in §5 and in the record table below.
What happened since: **the padded plane + the panel kernel** (records
[150](./cuda_optimization_steps/150-q80-panel-kernel-win.md)–[152](./cuda_optimization_steps/152-q80-panel-default.md))
moved the q8_0 prefill GEMM onto the wide raw kernel's `Q80` arm with a 48-byte padded weight plane, **on by
default**:

| stage | `pp2048` (0.6B Q8_0) | vs llama (same session) |
|---|---:|---:|
| campaign start (record [122](./cuda_optimization_steps/122-c4-vs-llama-same-cell.md)) | 8 129 | 2.41× |
| occupancy work (records 129–131) | 10 678 | 2.17× |
| **padded plane + panel kernel (records 150–152)** | **≈15 800** | **1.47×** |

`attn_q` on the panel arm is **−53.8 % cycles** (record 150), with sectors **7.34 M against the native
20.45 M** and instructions 24.9 M against 44.3 M (record 156). All bit-identical.

<figure class="book-figure">{{#include figures/150-cpg-candidate-ladder.svg}}</figure>

*Figure 150.8 - the candidates the campaign carried, cheapest first, with their recorded verdicts: the A-side
panels measured flat (records 139/140/142), the B side and the cross-k-tile pipeline bounded by the staging share
(143), the q8_0 port correct but 2× slower (147). The candidate that is left is not on this ladder: it is a
schedule (records 158/159).*

**The five candidates after that were measured and none paid**: the 64-row B tile reaches two blocks/SM and
loses 1.3 % (record [153](./cuda_optimization_steps/153-q80-tile64-negative.md)), `cp.async` for the B payload is
flat (record [154](./cuda_optimization_steps/154-q80-cpasync-b-negative.md)), per-class tile selection for small
`nt` is flat (record [155](./cuda_optimization_steps/155-q80-tile-select-negative.md)), stream-K was judged "not
indicated" on *our* grid (record [156](./cuda_optimization_steps/156-panel-kernel-counters.md)), and reading the
raw 34-byte blocks in the panel arm is slower (record [157](./cuda_optimization_steps/157-q80-raw-arm-read.md)).

**Then llama's inner loop was decomposed** (records
[158](./cuda_optimization_steps/158-llama-inner-loop-counters.md), [159](./cuda_optimization_steps/159-llama-memory-profile.md)),
with two findings that change what a rewrite has to be:

1. **llama runs stream-K for q8_0 on this GPU**: `mul_mat_q<8, 128, 0>` with a **48-block grid (one block per
   SM)** plus a `mul_mat_q_stream_k_fixup` kernel after every matmul; `I = J = 128`, `K_vram = 256`, 256 threads,
   synchronous staging, **no `cp.async`** in `mmq*`, `get_int_b2` two-`u16` loads, `block_q8_1` activations
   (36 B), raw 34-byte weight blocks, `ldmatrix` present.
2. **The remaining gap is locality, not request size**: at the same class, our panel kernel issues **half** the
   load requests of llama (425 984 vs 851 968, 17.2 sectors each vs 5.69) and reads **2.02×** the L2 sectors
   (4 973 723 vs 2 459 258). The block-size difference (48/34 × 40/36 ≈ 1.26×) explains only part; the rest is
   L2 redundancy from our `KDR=4` k-tile loop and `(nt/128)×(od/128)` grid against llama's `K_vram` tiling and
   stream-K ordering.

**So the rewrite target is a schedule**: a stream-K panel kernel (one persistent block per SM, `K_vram` tiling,
fixup) with 34-byte raw weight blocks and `block_q8_1` activations. It is a project, not a patch — and the next
section names its phases.

### The rewrite project (#977): from 1.47× to **0.96×** (we are faster)

The ticket's P0–P4 phases and their records:

| record | what | result |
|---|---|---|
| [160](./cuda_optimization_steps/160-q80-rewrite-p0-baseline.md) | P0 frozen baseline | 15 723–15 880 tok/s; attn_q 795 217 cycles |
| [161](./cuda_optimization_steps/161-q8_1-scoping.md) | P1 scoping | llama's `block_q8_1_mmq` has f16 partial sums; erratum: the q8_0 sum is unused → 36 B is bit-identical |
| [162](./cuda_optimization_steps/162-q80-a-pad36.md) | P1 | q8_0 activation 36 B: sectors −16 %, wall **+5.2 %** |
| [163](./cuda_optimization_steps/163-q80-single-a-quantize.md) | bug found while starting P2 | the activation was quantized **twice** per GEMM; reorder: wall **+23 %** → 20 467 |
| [164](./cuda_optimization_steps/164-q80-panel-raw34-negative.md) | P2 raw weights | 0.941×, reverted |
| [165](./cuda_optimization_steps/165-q80-split-plane.md) | P2 split weight plane | L2 −30 %, wall flat → **memory premise falsified** |
| [166](./cuda_optimization_steps/166-q80-instruction-attribution.md) | attribution | rescale identical; +4.2 M instructions in the staging/bookkeeping |
| [167](./cuda_optimization_steps/167-q80-a-scale-f32.md) | A scale f32 in staging | instructions −4.1 %, wall +1.4 % → 20 565 |
| [168](./cuda_optimization_steps/168-q80-kd-hoist-negative.md) | chunk-loop hoist | ptxas regression, reverted |
| [169](./cuda_optimization_steps/169-q80-b4slots.md) | 4-slot B, 2 blocks/SM | cycles −16 %, wall **+8.7 %** → 22 536 |
| [170](./cuda_optimization_steps/170-q80-b4slots-cross-cell.md) | cross-cell | pp512–2048 win, pp256 flat, other paths unchanged |
| [171](./cuda_optimization_steps/171-q4k-wide-4slots.md) | q4_K arm (opt-in) | forced-wide +11.9 %, default untouched |
| [172](./cuda_optimization_steps/172-q80-last-3pct-analysis.md) | last-3 % analysis | same issue rate, 16 % more instructions, 24 % in staging |
| [173](./cuda_optimization_steps/173-q80-a48-uint4-negative.md) | 16-B-aligned A plane | instructions −11.9 %, wall 0.980×, reverted |
| [174](./cuda_optimization_steps/174-q80-a-swz-prepass.md) | **pre-swizzled A prepass** | instructions −15.6 %, cycles −6.0 %, wall **+8.3 %** → **24 216 tok/s, 0.962× llama** |
| [175](./cuda_optimization_steps/175-q80-a-swz-scope.md) | scope check | q8_0 panel arm only; 7B Q8_0 +13.2 %; other arms/decode unchanged |
| [176](./cuda_optimization_steps/176-q80-a-swz-portability.md) | portability | not GB10-specific (plain CUDA, sm_80+ floor, per-device KDR) |
| [177](./cuda_optimization_steps/177-q80-remaining-room.md) | remaining room | GEMM at parity in instructions (0.982×); the rest is stalls; no GEMM lever left |
| [178](./cuda_optimization_steps/178-q80-prepass-cost.md) | follow-up | the activation prepass is 12.06 ms per pass = **14.3 %** of the wall → **#1002** |
| [179](./cuda_optimization_steps/179-q80-a-fuse-producers.md) | follow-up fusion | RMSNorm/SwiGLU write the plane: **pp2048 +5.8 % → 25 561 tok/s**, prepass launches 110 → 28 per pass; attention landed in 180, skip-f32 in 181 |
| [180](./cuda_optimization_steps/180-q80-attn-output-fusion.md) | follow-up fusion | attention output writes the plane: **pp2048 +1.7 % same-session → 25 390 tok/s**, prepass launches 28 → 0 per pass; skip-f32 landed in 181 |
| [181](./cuda_optimization_steps/181-q80-skip-f32.md) | follow-up fusion | q8_0 producers skip the f32 output: **pp2048 +7.8 % same-session → 27 387 tok/s**, ~1.50 GiB/pass dead f32 write removed; RMSNorm/SwiGLU/attention all skip |
| [193](./cuda_optimization_steps/193-gb10-7b-q80-ratio.md) | #1067 cross-cell | same-session 7B Q8_0 on GB10: pp512 **1.1598×**, pp2048 **1.1162×** vs llama; missing reference row filled; #871 closes |
| [194](./cuda_optimization_steps/194-05b-tail-raw-nb.md) | #1068 0.5B tail | legacy raw-NB + Q8_0 panel now cover hidden 896: GB10 Q4_0 **0.9834×**, Q4_K_M **0.9571×**, Q5_K_M **1.1439×** vs llama (15.5k→28.7k, 14.9k→26.9k, 9.4k→31.7k); A2000 0.879/0.875/0.927 (#1074); parity/identity/suite green |
| [195](./cuda_optimization_steps/195-05b-tail-p3-fusion-staging.md) | #1074 0.5B tail residual | mode-1 tail producer fusion + TAIL8 walign-8 staging: GB10 Q4_0 **1.0588×**, Q4_K_M **1.0538×**, Q5_K_M **1.1542×** vs llama (all ≥1.0 target; 31.1k/29.7k/31.9k); A2000 0.928/0.932/0.932 (0.95 bar missed 1.8–2.2 %, accepted); parity + fused-tail test, identity, regression, suite 687/0/22 |
| [196](./cuda_optimization_steps/196-7b-q40-centering-full-staging.md) | #1065 7B Q4_0 centering recovery | exact SWAR centering + Q4_0 whole-tile `FULL` staging: GB10 7B Q4_0 **4,008.0 tok/s** vs pre-#1039 4,005.0 (**1.0008×**) and master 3,951.9 (**1.0142×**); Q5_0 keeps SWAR only; parity, identity, 11-cell regression, suite 687/0/22; A2000 retest: parity/identity/suite 689/0/23 (903/0/64), 7B Q4_0 1.0402× pre / 1.0067× master, 0.6B Q5_0 +2.42%, regression 0.9994–1.0265× |
| [197](./cuda_optimization_steps/197-a2000-06b-q5k-mode2.md) | #1072 A2000 0.6B residual | Q5_K joins K-quant mode-2 skip-write under `MINFER_MMQ_Q5K_NB`: A2000 0.6B Q5_K_M **0.9926× llama** (11,774.8 vs 11,863.1; **+3.75 %** over baseline, separated), Q5_0 1.0034× (already #1065), Q5_1 0.9713× accepted (`FULL` LEG4 rejected at 0.9920×); GB10 regression 0.6B Q5_K_M **1.0841×**, 7B Q5_K_M **1.0853×**, all 11 cells ≥0.98; suite 688/0/22 GB10 + 690/0/23 A2000; no env default/`W_dsc`/format change; default Q5_K_M producer path moves to mode 2 |
| [198](./cuda_optimization_steps/198-pad40-attn-output-fusion.md) | #1081 pad40 attention-output fusion | `PAD40OUT` FA epilogue + `fused_a_pad40` strict raw-NB consumer window; standalone `quantize_q8_0_pad40_t` **56 → 0 launches** (1,354→1,298; 1,356→1,300). A2000 0.6B: Q5_K_M **+2.69 %** (1.0195× llama), Q5_1 **+2.82 %** (0.9963× llama), Q5_0 +2.54 %, Q4_0 +2.67 %, Q4_1 +2.79 %, Q8_0 +0.08 %; GB10: Q5_K_M **+3.46 %**, Q4_0 **+4.05 %**, Q5_1 +2.15 %, Q5_0 +3.32 %, Q4_1 +3.57 %, Q4_K_M +3.98 %, Q6_K +4.16 %, Q8_0 +0.43 %; all bars pass, identities/kernel byte-identity/packed-KV/fallback tests green; 7B GB10 regression; non-256 widths handed to #1084 |
| [199](./cuda_optimization_steps/199-pad40-attn-output-tail-fusion.md) | #1084 pad40 attention-output tail fusion | `PAD40TAIL` template zero-fills `[nchunk, nchunk_pad)` for non-256 widths; whole-256 `PAD40OUT` SASS byte-identical to #1081; tail legacy consumers enter a mode-1-only strict window, whole-256 mode-2 skip unchanged. `quantize_q8_0_pad40_t` **48 → 0** (pure legacy; mixed HF Q4_K_M/Q5_K_M 72 → 24). GB10 0.5B: Q4_0 **+1.59 %**, Q5_0 +1.57 %, f6 Q5_1 +1.64 %, Q4_K_M +1.82 %, Q5_K_M +1.45 %; A2000: Q4_0 **+1.27 %**, Q5_0 +1.22 %, f6 Q5_1 +1.44 %, Q4_K_M +1.28 %, Q5_K_M +1.21 %; all bars pass, whole-256 controls 0.998–1.008×, identities/SASS/suites green |
| [200](./cuda_optimization_steps/200-mixed-attn-norm-producer-fusion.md) | #1087 mixed attn-norm producer | strict mode-1 legacy+Q8_0 direct window (legacy consumers before Q8_0); existing producer writes f32 + `pad40_t`, Q8_0 v panel unchanged. `quantize_q8_0_pad40_t` **24 → 0**, `rms_norm_f32` **24 → 0**, `rms_norm_quant_f32_t` 70 → 94, total launches **1212 → 1188 / 1210 → 1186**. GB10: Q4_K_M 1.0001×, Q5_K_M **1.0114×**; A2000: Q4_K_M 1.0001×, Q5_K_M 1.0035×; controls 0.9959–1.0078×; ≥1.010 mixed-cell bar **MISSED** on A2000 (accepted with attribution; launch-count value); no kernel/SASS/env/format change; dual-plane follow-up #1090 |
| [201](./cuda_optimization_steps/201-dual-plane-mixed-attn-norm-producer.md) | #1090 dual-plane mixed producer (trial) | one-pass `rms_norm_quant_dual_f32_t` writes `pad40_t` + Q8_0 panel swz and mode 2 skips f32; `quantize_q8_0_a_swz` **24 → 0**, `rms_norm_quant_f32_t` 94 → 70, `rms_norm_quant_dual_f32_t` 0 → 24, total launches **1188 → 1164 / 1186 → 1162**. A2000 Q4_K_M **1.0084×**, Q5_K_M 1.0055× — ≥1.010 mixed-cell bar **MISSED**; GB10 noisy cells rerun 1.0084×/1.0137× with 0.995 controls missed (self-noise 0.9939–1.0094×); existing producer SASS identical; identities/suites/regressions/mutations recorded; **measured no-go, candidate not merged** |

At the end of the rewrite project (#977), the same-session comparison (`pp2048`, 0.6B Q8_0) was
**minfer 24 216 tok/s, llama 23 295** → the q8_0 prefill GEMM was **1.04× faster** than llama.cpp
(campaign start: 2.41× slower). `attn_q` cycles 562 887 against llama's 552 276, instructions 20.2 M
against 20.6 M — the instruction gap is closed.

The three follow-ups then took the remaining prepass and dead f32 write out of the prefill:
[#1002](https://github.com/yusiwen/minfer/issues/1002) fused the activation prepass into
RMSNorm/SwiGLU (record [179](./cuda_optimization_steps/179-q80-a-fuse-producers.md); same-session
`24 170 → 25 561 tok/s`, +5.8 %), [#1005](https://github.com/yusiwen/minfer/issues/1005) fused the
attention-output prepass into the FA prefill (record
[180](./cuda_optimization_steps/180-q80-attn-output-fusion.md); `24 970 → 25 390 tok/s`, +1.7 %,
removing the last 28 `quantize_q8_0_a_swz` launches per pass), and
[#1006](https://github.com/yusiwen/minfer/issues/1006) skipped the fused producers' f32 output write
(record [181](./cuda_optimization_steps/181-q80-skip-f32.md); `25 413 → 27 387 tok/s`, +7.77 %,
saving 10.91 ms over two passes in `nsys`). The current-master same-session measurement at the top of
this section is **27 491.5 against 23 053.3 tok/s = 1.193×**.

**7B Q8_0 (2026-12-19, #1067, record [193](./cuda_optimization_steps/193-gb10-7b-q80-ratio.md)):**
the previous GB10 evidence was 0.6B `pp2048` only; the missing 7B reference row is now measured
same-session against llama `ca3d5a3e1` (3-part `qwen2.5-7b-instruct-q8_0`, 5 strict alternating
rounds): **pp512 3,662.9 vs 3,158.3 = 1.1598×**, **pp2048 4,184.7 vs 3,749.0 = 1.1162×**; both
`>= 1.00` bars pass with separated ranges. So GB10 leads on 7B Q8_0 as well; A2000 7B Q8_0 is now
0.9694× after aligned-u32 raw read + skip-f32 (record 208; 0.8696× at record 207, 0.2923× at 187);
2080 Ti 0.1912× remains #1071, with #1068 (0.5B tail), #1069 (A2000 7B default), #1070 (closed by 207), #1071
(Turing path) and #1072 (A2000 0.6B residual, low priority) opened from the same review.

**0.5B non-256 tail (2026-12-19, #1068, record [194](./cuda_optimization_steps/194-05b-tail-raw-nb.md)):**
the cached 0.5B `Q5_K_M`/`Q4_K_M` 896-wide weights are legacy q5_1/q5_0 (plus half-layer q8_0
attn_v), not Q5_K. Extending the legacy raw-NB path to whole 32-block K (A-prepad to 8-chunk
tiles, tail-safe staging) and the Q8_0 panel to `id % 32 == 0` moved GB10's 0.5B cells
**Q4_0 15,498.3 → 28,745.8 tok/s (0.9834× llama, 1.855× over pre-#1068)**, **Q4_K_M 14,945.7 →
26,930.7 (0.9571×, 1.802×)**, **Q5_K_M 9,434.9 → 31,672.9 (1.1439×, 3.357×)**; all 0.95 bars
pass, generic controls unchanged, 0.6B/7B regression 0.994–1.009. A2000 improves to
**0.8792× / 0.8753× / 0.9269×** (old 0.4701× / — / 0.3022×) but misses the 0.95 bar — residual in
[#1074](https://github.com/yusiwen/minfer/issues/1074); the target ≥1.0× holds on Q5_K_M, with
Q4_0/Q4_K_M at 0.983×/0.957× and tail producer fusion (P3) left as a follow-up.

**0.5B tail residual (2026-12-19, #1074, record [195](./cuda_optimization_steps/195-05b-tail-p3-fusion-staging.md)):**
attribution on A2000 put the #1068 gain almost entirely on P1 (legacy raw-NB tail; P2 ≤0.5 %). Two
levers landed: mode-1 fused RMSNorm/SwiGLU producers now write the padded `nchunk_pad` plane for
whole-32-value tails (mode 2 stays whole-256), and a `TAIL8` kernel specialization handles the
8-mod-16 row stride of Q4_0/Q5_0 tails (16-B loads on aligned rows, two uint2 on odd rows; full-256
codegen untouched). GB10 now clears the ≥1.0 target on all three cells — **Q4_0 31,068 tok/s
(1.0588× llama), Q4_K_M 29,662 (1.0538×), Q5_K_M 31,949 (1.1542×)**; A2000 rises to **0.9279× /
0.9320× / 0.9319×** from 0.875/0.880/0.927 (#1068) and 0.474/0.481/0.303 (pre-#1068), still
1.8–2.2 % short of the 0.95 bar and accepted with the residual attributed to odd-row 8-B staging,
the generic partial k-tile, attention-output prepass and per-k-tile tail overhead
([#1074](https://github.com/yusiwen/minfer/issues/1074) closes with record 195).

**7B Q4_0 centering recovery (2026-12-20, #1065, record [196](./cuda_optimization_steps/196-7b-q40-centering-full-staging.md)):**
#1064's one range flag (7B Q4_0 0.9935×) was tied to #1039's centered-nibble arithmetic. On
GB10 `sm_121` `__vsubss4` is emulated as an ~8-instruction pre-IMMA sequence, and #1068/#1074's
runtime tail/walign branches were still carried by the whole-256 path. Exact **SWAR** centering
(byte-identical to `__vsubss4` on the legal nibble ranges, preserving #1039's raw==generic parity)
plus a Q4_0 whole-tile **`FULL`** staging specialization restores the 7B cell: three-arm
`pp2048` (pre-#1039 `2c1a41c` / master `d06cb8f` / candidate) reads **4,005.0 / 3,951.9 / 4,008.0
tok/s = 1.0008× pre-#1039 and 1.0142× master** (ranges overlap pre-#1039, separate from master);
0.6B Q4_0 +0.31 %, 0.6B Q5_0 +0.08 % (SWAR only — `FULL` measured −1.8 % there and was rejected),
0.5B Q4_0 f16-KV +1.12 %. Parity, greedy identity, the 11-cell GB10 regression matrix and the
full suite are green; #1065 closes with record 196. The A2000 retest after the host powered on
(2026-12-20, §4.1) is green too: parity/identity and full suite 689/0/23 (903/0/64), 7B Q4_0
1,460.0 tok/s = 1.0402× pre-#1039 / 1.0067× master, 0.6B Q4_0 +0.90 %, Q5_0 +2.42 %, 0.5B +1.70 %,
and the 5-cell A2000 regression 0.9994–1.0265× (all ≥0.99 bars pass).

**A2000 0.6B residual (2026-12-20, #1072, record [197](./cuda_optimization_steps/197-a2000-06b-q5k-mode2.md)):**
the same-session A2000 control reproduced the open residual after #1065: **Q5_K_M
0.9567×** (11,349.0 vs llama 11,863.1), **Q5_1 0.9702×**, while **Q5_0 was already
1.0022×** from the SWAR center. The `nsys` census showed the Q5_K/Q6_K mix kept
mode-1 producers (`swiglu_quant_f32_t` 18.66 + `rms_norm_quant_f32_t` 15.28 ms /
two passes) because Q5_K cleared `nb_bt_only` and the strict mode-2 window only
admitted Q4_K/Q6_K. Admitting Q5_K under `MINFER_MMQ_Q5K_NB` moves the producers
to `_nw` (12.10 + 7.94 ms; 13.90 ms saved per two passes) and raises Q5_K_M to
**11,774.8 tok/s = 0.9926× llama, +3.75 % over baseline** (pre-registered
`>=0.98×` and `>=1.025×` bars pass, separated). The Q5_1 `FULL` LEG4 experiment
regressed (0.9920×) and was reverted; Q5_1 stays at **0.9713×**, accepted as a
low-priority residual attributed to the raw kernel and the common 2.7 % standalone
attention-output prepass (follow-up issue). GB10's 11-cell regression gains on
both Q5_K_M cells (**0.6B 1.0841×**, **7B 1.0853×**) with every other cell
0.9911–1.0010; suite, parity, identity and `nsys` liveness are green. No default
gate, format or `W_dsc` opt-in decision changed.

**Attention-output pad40_t fusion (2026-12-20, #1081, record
[198](./cuda_optimization_steps/198-pad40-attn-output-fusion.md)):**
the standalone `quantize_q8_0_pad40_t` prepass was the shared remainder on every
non-q8_0 cell (56 launches / two passes; 2.7–3.7 % of kernel time). #1081 adds a
`PAD40OUT` epilogue to `fa_prefill_kv`, records the plane in `MmqCache`, and
admits `Op::Attn` producers through the strict `fused_a_pad40` raw-NB window
(whole-256 width; mode 2 skips the f32 output, mode 1 keeps it). On A2000 the
0.6B cells gain **+2.54–2.82 %** (Q5_K_M **1.0195× llama**, Q5_1 **0.9963×
llama**); on GB10 **+2.15–4.16 %** across Q5_K_M/Q4_0/Q5_1/Q5_0/Q4_1/Q4_K_M/Q6_K,
with Q8_0 flat as the control. All pre-registered bars pass, identities are
identical across baseline/candidate/mode 1/unfused, the kernel test proves the
plane byte-identical to the standalone kernel, and the skip-failure fallback and
packed-q8_0 staged KV route are covered. Non-256 attention widths (0.5B 896)
remain on the standalone prepass and are handed to #1084.

**Pad40 tail fusion for non-256 widths (2026-12-21, #1084, record
[199](./cuda_optimization_steps/199-pad40-attn-output-tail-fusion.md)):**
the 0.5B hidden-896 attention output left 24-prepas launches per pass outside
#1081's whole-256 gate. #1084 zero-fills the padded tail chunks in a separate
`PAD40TAIL` template (the whole-256 `PAD40OUT` SASS stays byte-identical to
#1081) and admits legacy raw-NB tail consumers through a mode-1-only strict
window; whole-256 mode-2 skip, `kquant_skip_consumer_ready` and the weight
gates are unchanged. Pure-legacy 0.5B Q4_0/Q5_0/Q5_1 drop **48 → 0** prepass
launches; the mixed HF Q4_K_M/Q5_K_M files drop **72 → 24** (their 12 mixed
`attn_v` layers keep a q/k prepass). GB10 gains **+1.45–1.82 %** and A2000
**+1.21–1.44 %** across the 0.5B cells; whole-256 controls return to
0.998–1.008× (a runtime tail branch had cost 0.4–0.7 % before the template
split), all pre-registered bars pass, identities are identical, and the
kernel byte-identity, forced-mode-2 no-skip, map-strictness and packed-KV tail
tests are green. Non-256 Q8_0 attention output remains on its own path; the
mixed q/k prepass is taken up in #1087 (record 200).

**Mixed attn-norm producer fusion (2026-12-21, #1087, record
[200](./cuda_optimization_steps/200-mixed-attn-norm-producer-fusion.md)):**
the mixed HF Q4_K_M/Q5_K_M files kept 12 q/k `quantize_q8_0_pad40_t` launches
per pass because their `attn_norm` group mixes legacy q/k with a Q8_0
`attn_v`. #1087 admits a strict mode-1 direct/contiguous window where every
legacy consumer precedes the Q8_0 ones, so the existing fused RMSNorm
producer writes f32 + `pad40_t`: the standalone prepass and `rms_norm_f32`
drop **24 → 0** over two passes (`rms_norm_quant_f32_t` 70 → 94, total
launches 1212 → 1188 / 1210 → 1186), while the Q8_0 v panel path
(`quantize_q8_0_a_swz` 24) is unchanged. The wall gain is small, from +0.01 %
to +1.14 %: GB10 Q4_K_M 1.0001×, Q5_K_M 1.0114× (+1.14 %); A2000 Q4_K_M
1.0001×, Q5_K_M 1.0035× (+0.35 %). The fused producer's added cost nearly
equals the two removed kernels, and record 200's `0–0.35 %` range is its nsys
net kernel saving (0.02–0.35 %), not the wall range. The pre-registered ≥1.010
mixed-cell bar was met on GB10 (Q5_K_M 1.0114×) and **MISSED** on A2000; the
result was accepted after owner review with the miss recorded. Controls are unchanged
(0.9959–1.0078×; same-binary self-noise down to 0.9943×), identities/suites/
regressions are green. The dual-plane producer (also fusing
`quantize_q8_0_a_swz`, optionally skipping f32) is follow-up #1090; non-256
Q8OUT remains whole-256-only.

**Dual-plane mixed producer trial (2026-12-21, #1090, record
[201](./cuda_optimization_steps/201-dual-plane-mixed-attn-norm-producer.md)):** one dual-plane RMSNorm pass
writes the transposed `pad40_t` plane and the Q8_0 panel swz plane and
mode 2 skips f32; `quantize_q8_0_a_swz` drops **24 → 0** and total launches
**1188 → 1164 / 1186 → 1162** (exact on both boxes). The A2000 clean box gains
only **+0.84 % (Q4_K_M, separated)** and **+0.55 % (Q5_K_M)**: the dual kernel
still costs 1.82 ms over 24 launches, leaving a net 1.94–2.11 ms (0.71–0.79 %)
of two-pass prefill, below the pre-registered ≥1.010 mixed-cell bar. GB10’s
noisy cells rerun showed 1.0084×/1.0137× but missed the 0.995 floor on 0.5B
Q4_0/Q5_0 and its same-binary noise spans 0.9939–1.0094×. Existing producer
SASS is byte-identical, identities/regressions/suites/mutations are green, and
the candidate is **measured no-go, not merged** (trial branch kept for
provenance); non-256 Q8OUT remains whole-256-only.

## 7. Tickets and records

- Umbrella: [#871](https://github.com/yusiwen/minfer/issues/871); structural scope:
  [#894](https://github.com/yusiwen/minfer/issues/894) (closed with the "no countable lever" verdict);
  [#944](https://github.com/yusiwen/minfer/issues/944) (loop structure — both candidates measured, closed);
  [#955](https://github.com/yusiwen/minfer/issues/955) (**the padded plane + panel kernel**, completed: 1.47×);
  [#966](https://github.com/yusiwen/minfer/issues/966) (per-class tuning — three candidates measured, closed);
  [#973](https://github.com/yusiwen/minfer/issues/973) (llama's inner-loop decomposition, records 158/159);
  closed sub-steps: [#953](https://github.com/yusiwen/minfer/issues/953) (q8_0 on the raw panel — correct, 2×
  slower), [#882](https://github.com/yusiwen/minfer/issues/882) (premise falsified),
  [#884](https://github.com/yusiwen/minfer/issues/884), [#878](https://github.com/yusiwen/minfer/issues/878).
- The rewrite project: [#977](https://github.com/yusiwen/minfer/issues/977) (**closed — completed, 0.962×**;
  records 160–178), with the q4_K wide-arm ticket [#993](https://github.com/yusiwen/minfer/issues/993)
  (closed: forced-wide +11.9 %, default untouched, record 171) and the handed-off follow-up
  [#1002](https://github.com/yusiwen/minfer/issues/1002) (**closed — RMSNorm/SwiGLU fusion landed,
  record 179; +5.8 % pp2048**), with the remaining attention and skip-f32 work in
  [#1005](https://github.com/yusiwen/minfer/issues/1005) (**closed — attention-output fusion landed,
  record 180; +1.7 % same-session pp2048**) and
  [#1006](https://github.com/yusiwen/minfer/issues/1006) (**closed — f32 skip landed, record 181;
  +7.77 % same-session pp2048**), with the K-quant mode-2 window audit in
  [#1013](https://github.com/yusiwen/minfer/issues/1013) (closed) and its `kd == 8` follow-up
  [#1017](https://github.com/yusiwen/minfer/issues/1017) (closed).
- Cross-GPU validation: [#1010](https://github.com/yusiwen/minfer/issues/1010) (open — validate the
  #977/#1002 campaign on other CUDA GPU families). First matrix on nuc11 (RTX A2000 `sm_86`, RTX
  2080 Ti `sm_75`, CUDA 12.8): record [186](./cuda_optimization_steps/186-cross-gpu-matrix.md).
  A2000 beats llama on 0.6B Q8_0 (**1.0801× / 1.0968× / 1.1068×** at pp512/1024/2048); its
  same-session bars read #1002 +2.03 %, #1005 +0.87 %, #1006 +3.46 % (first two below their GB10
  bars, recorded). 2080 Ti resolves Turing (`mmq=false`), uses no panel/fusion/FA, and its f16
  fallback is **0.0295–0.0947×** vs llama prefill and **0.4304×** at tg128. The matrix found
  eight blockers (#1033–#1040). Six are closed: #1036/#1038 by record
  [187](./cuda_optimization_steps/187-memory-accounting-and-7b-default.md) (CUDA E4 counts
  resident weights/KV once; optional planes get a raw-aware per-load cap; Qwen3 tests use a
  4096-token context; 7B default now runs on A2000 **Q4_K_M 0.9112×**, Q5_K_M 0.8454×, Q4_0
  0.8399×, Q8_0 0.2908× and 2080 Ti **Q4_K_M 0.2269×**, Q8_0 0.1913×; GB10's 0.6B/7B Q4_K_M A/B
  is unchanged at 1.0099× / 0.9982× and its 7B Q8_0 false OOM is fixed at 3 657.61 tok/s),
  #1032/#1037 by PRs #1049/#1051, and **#1035/#1040 by record
  [188](./cuda_optimization_steps/188-stream-ordered-h2d-fill.md)**: oversized H2D fills are
  stream-ordered through the pinned ring, so mixed-offload long prefills are coherent and the
  A2000 14B split-decode parity passes; and **#1033 by record
  [189](./cuda_optimization_steps/189-avx2-q8-quant-parity.md)**: the x86_64 AVX2 Q8_0 quantizer
  now computes `id = 1/d` like scalar and CUDA (not `127/amax`, whose one-ULP difference flipped
  a round-ties-even byte), so `cuda_q8_0_store_matches_the_cpu_quantizer` passes on both nuc11
  cards; and **#1034 by record
  [190](./cuda_optimization_steps/190-fused-rope-contraction-parity.md)**: fused and unfused CUDA
  RoPE paths now call one explicit FMA helper, so the q/k sections match bit for bit on nuc11;
  and **#1039 by record
  [191](./cuda_optimization_steps/191-legacy-raw-centered-nibbles.md)**: Q4_0/Q5_0 raw-NB now
  center nibbles like generic, so raw and generic are bit-identical on A2000 and the 0.6B/0.5B
  greedy outputs match. **All eight blockers are closed and #1010's validation is complete**
  (#1031 closed 2026-12-19 with Q5_K W_dsc kept opt-in). Current suites: A2000 **689 / 0 / 23**,
  GB10 **687 / 0 / 22** (#1031); 2080 Ti **688 / 0 / 23** (record 191, not re-run; one platform-
  neutral test would derive 689 / 0 / 23).
- Non-raw prefill follow-up: [#1022](https://github.com/yusiwen/minfer/issues/1022) (phase 0 record
  [183](./cuda_optimization_steps/183-nonraw-prefill-baseline.md): Q5_K 0.266×, legacy 0.25–0.40×;
  phase 1 record [184](./cuda_optimization_steps/184-q5k-raw-decode.md): Q5_K raw-decode default-on
  **1.0177×** on 0.6B / **1.0030×** on 7B, opt-in W_dsc 1.0813× / 1.0317×
  (re-measured after the #1031 MatMul-only skip at 1.0820× / 1.0307×; 91.00 MiB / 1.292 GiB;
  #1031 kept it opt-in because the 7B plane clashes with the A2000 12 GB optional-plane cap);
  phase 2 record
  [185](./cuda_optimization_steps/185-legacy-raw-decode.md): legacy raw-NB + mode-2 skip default-on,
  Q4_0/Q4_1/Q5_0/Q5_1 **1.1707×/1.1822×/1.1351×/1.1342×** and 7B Q4_0 **1.0444×**; phases
  [#1023](https://github.com/yusiwen/minfer/issues/1023) closed,
  [#1024](https://github.com/yusiwen/minfer/issues/1024) and
  [#1025](https://github.com/yusiwen/minfer/issues/1025) landed; [#1022](https://github.com/yusiwen/minfer/issues/1022)
  complete). The post-#1039 GB10 Q4_0/Q5_0 `pp2048` refresh (#1058) is in
  [record 191](./cuda_optimization_steps/191-legacy-raw-centered-nibbles.md) §3.5: raw/generic
  **2.94× / 2.77×**, raw/llama **1.1676× / 1.1158×**, no regression beyond run-to-run spacing;
  the record-185 numbers above are the pre-#1039 measurement. A post-#1022 regression A/B on
  GB10 (#1064, record [192](./cuda_optimization_steps/192-post-1022-gemm-regression.md)) re-ran
  11 default prefill GEMM cells against the #1022 merge `962cd67`: 10/11 stay within
  0.9968–1.0068× with overlapping ranges; 7B Q4_0 is 0.9935× (range flag) and attributable to
  #1039's centering; follow-up [#1065](https://github.com/yusiwen/minfer/issues/1065) is resolved by
  record [196](./cuda_optimization_steps/196-7b-q40-centering-full-staging.md), which restores
  7B Q4_0 to 1.0008× pre-#1039 (4,008.0 vs 4,005.0 tok/s) and 1.0142× master. On A2000
  (record
  [186](./cuda_optimization_steps/186-cross-gpu-matrix.md)) the
  default-on raw-NB cells are **Q5_K_M 0.9550×** (W_dsc 0.9763×, +2.23 %), **Q4_0 0.9899×, Q4_1
  1.0250×, Q5_0 0.9556×, Q5_1 0.9626×**; measured only, no default change. Q4_0 raw-NB greedy
  diverges on A2000 (#1039); 7B default is unblocked by #1038 (record
  [187](./cuda_optimization_steps/187-memory-accounting-and-7b-default.md): A2000 0.91×/0.85×/0.84×/0.29×
  for Q4_K_M/Q5_K_M/Q4_0/Q8_0; 2080 Ti defaults 0.23×/0.24×/0.22×/0.19×), and the 2080 Ti fallback
  is ~0.03× vs llama.
- Upstream (attention, now at parity): [#845](https://github.com/yusiwen/minfer/issues/845),
  [#858](https://github.com/yusiwen/minfer/issues/858), [#862](https://github.com/yusiwen/minfer/issues/862),
  [#865](https://github.com/yusiwen/minfer/issues/865).
- Excluded by measurement: weight repacking ([#433](https://github.com/yusiwen/minfer/issues/433)), the p32
  plane (record [125](./cuda_optimization_steps/125-q80-gemm-p32-plane.md)), `KD=16` (record
  [124](./cuda_optimization_steps/124-q80-gemm-staging-depth.md)).
- The evidence trail, in order: records [122](./cuda_optimization_steps/122-c4-vs-llama-same-cell.md) →
  [123](./cuda_optimization_steps/123-q80-gemm-decomposition.md) → 124 → 125 → 126 → 127 → 128 → 129 → 130
  → 131 → 132 → 133 → 134 → 135 → 136 → 137 → 138 → 139 → 140 → [141](./cuda_optimization_steps/141-loop-step0-anchor.md)
  → 142 → 143 → [144](./cuda_optimization_steps/144-gemm-instruction-mix.md) → 145 → 146 → 147 → 148 → 149 →
  150 → 151 → 152 → 153 → 154 → 155 → 156 → 157 → 158 → 159 → 160 → 161 → 162 → 163 → 164 → 165 → 166 →
  167 → 168 → 169 → 170 → 171 → 172 → 173 → 174 → 175 → 176 → 177 → 178 → 179 → 180 → 181.

## 8. How these numbers were taken

- **Same protocol on both engines**: `ncu --kernel-name regex:<kernel> --launch-skip 0 --launch-count 7
  --metrics gpu__time_duration.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__inst_executed.sum`,
  root plus the system loader, one `pp2048` pass, llama via `llama-bench -p 2048 -n 0 -r 1 -ub 2048 -fa on`.
- **Absolute µs from `ncu` are not comparable across sessions** (record 123's erratum: the same command
  shape reproduces 1.6–3.3× different numbers). Only *within-run* ratios and the wall are compared.
- **Wall numbers** come from `bench -p 2048 -n 8 -r 3` on an idle device, as medians of alternating rounds,
  and a change lands only if it clears its pre-registered bar with a same-binary A/B.
- **Current-master check (2026-12-17)**: §6's 1.193× comparison used the wall protocol above in five
  strict alternating rounds (`minfer bench -p 2048 -n 8 -r 3 --n-ctx 4096`, its `pp2048` row, against
  `llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`). A prefill-only `bench -p 2048 -n 0
  -r 3` run on the same binary gave the same ratio within noise (1.19×).
- **Bit identity** is a gate, not a nicety: every landed step in this line passed
  `cuda_prefill_mmq_parity` and a 65/65 dump comparison; every reverted one was bit-exact too, which is why
  the verdicts are about performance and never about correctness.

<- [Index of the step records](./cuda_optimization_steps/index.md) · [Decode campaign](./CUDA-DECODE-CAMPAIGN.md) ·
[Backend design](./CUDA-BACKEND-DESIGN.md) · [llama.cpp MMQ analysis](./LLAMA-CPP-MMQ-ANALYSIS.md)
