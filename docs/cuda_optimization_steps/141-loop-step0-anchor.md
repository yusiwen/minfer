# 141 · #944 step 0 — the loop-rewrite bar anchored on **elapsed cycles** (and why not µs)

> **Result**: the two anchors the loop-structure ticket is judged on, captured singly so each reports its own
> clock: `attn_q` **1 771 129 elapsed cycles**, `ffn_down` **2 487 919**, i.e. a **1.4047** ratio — and both
> counters unchanged from record 136 (20.45 M / 44.30 M sectors/instructions for `attn_q`, 30.67 M / 65.67 M for
> `ffn_down`). Because a cycle count is clock-independent, this is the anchor the bar uses; record 123's
> absolute µs remain retired.
> **Date**: 2026-12-10. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle
> (0 % utilisation, 208 MHz before the run).

## 1. The capture (one launch per invocation, so each reports its own lock)

```bash
ncu --kernel-name regex:mmq_nt_kernel --launch-skip <0|6> --launch-count 1 \
    --section SpeedOfLight \
    --metrics gpu__time_duration.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum \
    /lib/ld-linux-aarch64.so.1 --library-path /usr/lib/aarch64-linux-gnu:/usr/local/cuda-13.0/lib64 \
    ./target/release/minfer bench -p 2048 -n 0 -r 1 --n-ctx 4096 <0.6B Q8_0>
```

| class | grid | SM freq | **elapsed cycles** | instructions | sectors |
|---|---:|---:|---:|---:|---:|
| `attn_q` (`--launch-skip 0`) | 32×32 | 2.15 GHz | **1 771 129** | 44 302 336 | 20 447 232 |
| `ffn_down` (`--launch-skip 6`) | 32×16 | 2.15 GHz | **2 487 919** | 65 667 072 | 30 670 848 |
| ratio | | | **1.4047** | 1.48 | 1.50 |

The counters reproduce record 136 exactly, which is the check that this capture is the same kernel state the
campaign's other numbers were taken on. The clock also matched (2.15 GHz both), so cycles and µs agree here —
but **cycles are the anchor** because they do not depend on that.

## 2. Why cycles and not µs

Record 123's erratum: the same command shape reproduces **1.6–3.3×** different absolute µs on this box,
depending on the lock. `Elapsed Cycles` is a count of device clock ticks for that launch, so a re-capture on
another day, another lock, or another clock policy gives the same number for unchanged code. The bar is
therefore expressible without the lock in it, which is what record 123 could not do.

## 3. The bar this anchors (#944)

1. **`ffn_down` elapsed cycles ≤ 2 363 523** (a **≥5 %** fall from 2 487 919), captured singly as above.
2. **`pp2048` wall ≥3 %** over a same-session baseline in a 5-round two-binary A/B (reference: record 140's
   baseline re-read 10 770.3 tok/s; record 134's 10 677.7).
3. **No class regresses**: `attn_q`'s cycles must not rise, and the `attn_k`/`attn_v`/`attn_o` ratios to
   `attn_q` must hold.

**A step must clear (1) *and* (2).** A change that moves only counters is not admissible any more — records
132/133/139/140 are the four interventions that established that.

## 4. What the numbers say about where the loop loses

Both classes run at ~2.15 GHz and issue **25.0** (`attn_q`) and **26.4** (`ffn_down`) warp instructions per
cycle; the kernel's SM throughput is 27.5 % (record 131). So per cycle the machine is issuing *about a quarter*
of what it could, and the sectors/instructions are not the limiting resource (four independent interventions).
The difference between the two classes is the K depth per output — `ffn_down` has 3× the K of `attn_q` for
half the `od` — which is exactly the axis a k-tile pipeline shortens: the same number of barrier-separated
stages, each waiting on its own staging.

<- [140 · #894: the 48-byte-padded panel is also flat](./140-panel-pad48-neutral.md) · [Index](./index.md)
