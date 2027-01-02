# 142 · #944 candidate 1 — cross-k-tile async staging on the A panel: **cycles −4.6 % on `ffn_down`, wall +0.4 %** (REVERTED, and it tells us where to go next)

> **Result**: the A panel was staged with 8-byte `cp.async` copies issued **before** the current tile's mma and
> waited on at the **end** of the loop body — a real cross-k-tile double buffer over the coalesced panel
> transport. Bit-exact, and it produces the **first positive cycle signal in this series**: `ffn_down`
> **2 487 919 → 2 372 844 cycles (−4.6 %)**, at the cost of **+37 % instructions** (65.7 M → 89.9 M). The wall
> is **+0.4 %** (1.0036×), because `ffn_down` is only ≈8 % of the wall. `attn_q` is **flat** (1 771 129 →
> 1 778 277, +0.4 %). Both bars missed, so reverted — but the mechanism works where the A panel dominates.
> **Date**: 2026-12-10. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What was built

- `mmq_cp_async8` + `commit_group` / `wait_group 0`; `mmq_stage_a_async` copies each 40-byte raw block as five
  8-byte async segments (the coalesced panel form of records 139/140).
- The loop issues tile *k+1*'s copies **before** the mma of tile *k*, and waits **after** it:

```cpp
MMQ_STAGE_TILE(0, 0); cp.async.wait_group 0; __syncthreads();
for (kt = 0; kt < nktile; ++kt, buf ^= 1) {
    if (kt + 1 < nktile) { MMQ_STAGE_TILE(kt + 1, buf ^ 1); commit; }   // async, overlaps the mma
    ...mma on buf...                                                      // raw-block fragment reads
    cp.async.wait_group 0; __syncthreads();
}
```

- The A tile is the raw 40-byte-block panel (scale and sum read from offsets 0/36, no separate planes);
  shared memory (smem) is 22 528 B at depth 2, so four resident blocks still fit.

## 2. Measurement — and it is the first movement in the right direction

| class | anchor (record 141) | this build | |
|---|---:|---:|---:|
| **`ffn_down`** | **2 487 919 cycles** | **2 372 844** | **−4.6 %** |
| `attn_q` | 1 771 129 cycles | 1 778 277 | +0.4 % |
| `ffn_down` instructions | 65 667 072 | 89 884 672 | **+37 %** |
| wall (`pp2048`, 5-round A/B) | 10 809.3 tok/s | 10 847.7 | **1.0036×** |

The wall barely moves for an arithmetic reason: the 46.8 %, 31.1 % and 22.1 % shares in record 134 are shares
of the GEMM family's time, not of the wall, and `ffn_down` is one of the four classes in the 22.1 % group. A
4.6 % cut in that one class is ≈0.4 % of the wall — exactly what was measured. `attn_q` (31 % of the family)
did not gain at all, and that is the informative part: the A panel is **54 %** of the staged bytes for
`attn_q` and **70 %** for `ffn_down`, so the overlap only pays where the activation side dominates.

## 3. Why this is the most useful negative result in the series

Records 132/133/139/140 each changed the staging and left the wall flat; record 135 grew the token tile instead
and lost 39 % of the wall (0.61×) with 3× the profiled class's global-load sectors. This one **changes time
while the counters move the wrong way** — cycles down 4.6 % while instructions rise 37 % — which isolates the
mechanism: **the win is the overlap, not the instruction count**, and the instruction growth is the price of the
raw-block transport.

It also names the next increment precisely: the **B (weight) panel** has never been async. For the wide classes
`ffn_gate`/`ffn_up` (46.8 % of the family) and `attn_q` (31.1 %), B is **46 %** of the staged bytes, and their
staging is still the synchronous per-element scatter. Applying this same cross-k-tile shape to B can reach
classes holding 78 % of the family's time, not just the one class holding ≈8 % of the wall.

## 4. The two candidates this leaves in #944

1. **B-side async panel** (the identified increment): same loop shape, weight side. It needs the q8_0 weight
   staging to become a raw copy first: q8_0's payload is plain bytes, but its scale plane and the other types'
   nibble math do not copy. So it is scoped to `TYPE == 0`, with the existing synchronous path kept for the
   rest.
2. **Warp specialisation** (candidate 2 in the ticket): unchanged in principle, but this result says the
   *transport* must be async before a producer warp is worth its issue-width cost.

## 5. Bar status

#944's bar: (1) `ffn_down` cycles ≤ 2 363 523 — came in at **2 372 844** (missed by **0.4 %**); (2) wall
≥3 % — came in at **+0.4 %**. Both missed, so the change is **reverted**. The ticket stays open for the B-side
increment, which is where this result points.

<- [141 · #944 step 0: the loop-rewrite bar anchored on elapsed cycles](./141-loop-step0-anchor.md) · [Index](./index.md)
