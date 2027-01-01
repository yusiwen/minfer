# 163 · #977 P2 pre-step — the q8_0 prefill ran its activation quantization **twice per GEMM**: +23 % wall for a dispatch-order fix

> **Result**: on master the panel arm's activation quantize **missed** the cache entry written by the preceding
> pad40 quantize (different layouts), so every q8_0 prefill GEMM quantized its `nt × id` activation **twice**.
> Moving the panel gate ahead of the pad40 quantize (so the panel path quantizes once and returns) takes `pp2048`
> **16 600 → 20 467 tok/s = 1.2329×** over P1's binary (5 alternating rounds, same session), bit-identical.
> Issue [#983](https://github.com/yusiwen/minfer/issues/983). **Date**: 2026-12-15. **Box**: `dgxspark`, idle.

## 1. The defect

`prefill_mmq`'s q8_0 path did this:

1. it set `a_cm = type_id == 0 && config.mmq_q80_kmajor` (`MINFER_MMQ_Q80_KMAJOR` defaults **true**), then
   called `mmq_quantize_native(x, id, nt, stream, cm=a_cm, pad36=false)` → a **pad40 chunk-major** plane in
   `buf_q8_prefill`, cached as `{cm: true, pad36: false}`;
2. the `#955 P2` panel arm then requested `mmq_quantize_native(..., cm=false, pad36=true)` — a different layout,
   so the cache **missed** and the quantizer ran a second time.

So each q8_0 matmul quantized the same activation twice — 28 layers × 7 matmuls at this shape.

## 2. Evidence that it was costing the wall

| build / knob | `pp2048` |
|---|---:|
| pre-P1 master, default (`KMAJOR=1`) | 15 935 tok/s |
| pre-P1 master, `MINFER_MMQ_Q80_KMAJOR=0` (the cache now hits: one quantize) | **19 018 tok/s** |

The knob only changes the layout name in the cache key. With `KMAJOR=0`, the panel arm's request (`cm=false`)
hits the pad40 entry, so the second launch disappears. **+19 %** from that alone.

## 3. The fix

The fix moves the panel gate (and its pad36 quantize) **before** the pad40 `mmq_quantize_native` call. The q8_0
panel path then quantizes once, launches, and returns; the pad40 quantize and the native fallback run only when
the panel arm declines.

| build | `pp2048` median | spread |
|---|---:|---|
| P1 (record 162) | 16 600 tok/s | 16 499–16 849 |
| **P1 + this reorder** | **20 467 tok/s** | 20 252–20 518 |
| ratio | **1.2329×** | |

Bit-identical: `cuda_prefill_mmq_parity` green (the values are the same, only the dispatch order changed).
Full CUDA lib suite: **664 passed / 0 failed / 21 ignored** (42.8 s).

## 4. Why the campaign had not seen it

Every wall comparison before this ran the same duplicate on both sides (the panel arm had been the default since
[#955 P4](./152-q80-panel-default.md)), so the cost was invisible to the A/B protocol. It appeared only when the
P1 pad36 change made the two layouts differ in a *second* field as well, which made the cache miss obvious in the
launch sequence.

## 5. Status of P2

This is the **pre-step** of P2: the P2 gate itself (raw 34-byte weight reads with llama's `K_vram` tiling, L2 ≤
3.2 M, wall ≥ +3 %) is still open. A separate trial of a chunk-major activation layout (the llama `q8_1_mmq`
transpose idea) cut the kernel's L2 reads by 15 % but left the wall flat (0.9945×), so it was not kept.

<- [162 · #977 P1: the q8_0 activation block at 36 bytes](./162-q80-a-pad36.md) · [Index](./index.md)
