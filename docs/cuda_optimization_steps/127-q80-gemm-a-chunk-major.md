# 127 · #871 step 5 — the chunk-major A scratch: +8.1% in its configuration, +10.3% against the shipped default (LANDED, opt-in)

> **Result**: the pad40 activation scratch can now be written **chunk-major** (a 32-k chunk's token
> blocks contiguous), so the prefill GEMM's A staging reads one coalesced run per chunk instead of one
> 40-byte block per token at an `nb32·40` stride. Bit-identical (65/65 dump files, with the same-binary
> determinism control) and measured on a quiet box: **8 694.4 → 9 398.9 tok/s (1.0810×)** against the
> same configuration without the layout, and **8 448.8 → 9 317.8 tok/s (1.1028×)** against the *shipped
> default* — i.e. the fused-A producer it replaces was net negative for a q8_0 prefill. Landed **opt-in**
> on a two-knob recipe (`MINFER_MMQ_Q80_KMAJOR=1` + `MINFER_MMQ_A_FUSE=0`) because the layout is only
> safe when the native quantize owns the scratch.
> **Date**: 2026-12-01. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0).

## 1. The traps (both found by gates, both recorded)

1. **ABI argument order.** The C entry `launch_quantize_q8_0_pad40` must keep `cudaStream_t stream`
   last, as the Rust `extern "C"` declaration does. With `cm` placed before `stream`, the int and the
   stream pointer were swapped at the ABI level, so the quantize wrote chunk-major while the GEMM
   staged row-major. `cuda_prefill_mmq_parity` caught it (`mmq_w80: max diff 36.604774 at 556`).
2. **A layout mismatch in the quantize cache re-derives a dead source.** Including the layout in the
   `MmqCache` hit key turns a mismatch into a **miss**, and the miss path re-runs the quantize *from
   the f32 `x`*. With a fused producer (mode 2) that source is no longer valid, so the result was
   silently wrong and **nondeterministic**: two identical runs differed in 51 of 65 dump files, KV
   values at 3.5e15, and no error was printed. The **same-binary determinism control** (two identical
   runs) localized it: master is 65/65 deterministic, a flag-off build of the new code was not.

**The consequence is the design gate**: chunk-major A is enabled only when the **fused A producer is
off** (`mmq_a_fuse_mode() == 0`), so the native quantize owns the scratch and no re-quantize can touch
a dead source. That is why the recipe has two knobs, and why the default path is byte-identical to
before this change.

## 2. Implementation

- `quantize_q8_0_pad40` gains `cm` (destination `(b·nt + t)·40` instead of `(t·nb + b)·40`): same
  math, same bytes, one index.
- `mmq_stage_a` / `mmq_nt_kernel` / `launch_mmq_nt` carry the flag. `mmq_quantize_native` takes it and
  keys the cache on it, and the dispatch sets it from the config **and** the fuse gate.

## 3. Measurements (quiet box, `bench -p 2048 -n 8 -r 3`, 3 alternating rounds, medians)

| comparison | without | with | |
|---|---:|---:|---|
| same configuration (`A_FUSE=0`), layout off vs on | 8 694.4 tok/s | **9 398.9** | **1.0810×** |
| shipped default vs (`A_FUSE=0` + A-cm) | 8 448.8 tok/s | **9 317.8** | **1.1028×** |

Bit identity: cm off vs on with `A_FUSE=0` gives **65/65 identical** dump files, and the same-binary
control run confirms the protocol is deterministic on this tree.

**The second row is the finding worth keeping**: the fused-A producer (a rms_norm/swiglu epilogue that
writes the quantized plane and skips the f32 write) is *net negative* for a q8_0 prefill. It saves a
launch and costs the GEMM its coalesced staging. Making that policy type-aware (no fusion for q8_0
consumers) is the follow-up that would let the recipe collapse to one knob.

## 4. Caveats

- The +8.1% row is the layout's own effect *inside* the fuse-off configuration; the +10.3% row is the
  net effect against today's shipped default. Both are the same binary and the same session.
- The weight-side chunk-major plane (record 126) is independent and remains its own opt-in knob; the two
  together are the "chunk-major planes" configuration.
- The fused producers (`rms_norm_quant_nw`, `swiglu_quant_nw` and their non-`nw` twins) still write the
  *transposed* planes, which is why they cannot feed a chunk-major native scratch. Plumbing `cm` through
  them is **not** the right fix, because they do not produce the native layout at all; the right fix is
  the type-aware fuse policy above.

<- [126 · #871 step 4: the chunk-major weight plane](./126-q80-gemm-chunk-major.md) · [Index](./index.md)
