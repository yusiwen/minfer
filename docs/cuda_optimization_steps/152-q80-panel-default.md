# 152 · #955 P4 — the padded plane and the panel kernel become the **default**

> **Result**: `MINFER_MMQ_Q80_PAD48` and the panel route now **default on**, so a stock q8_0 prefill runs the
> padded plane + the wide kernel's `Q80` arm: `pp2048` **15 835 tok/s** against llama.cpp's same-session
> **23 295** (gap **1.47×**), `pp512` **15 467**, bit-identical to the previous default over 40 greedy tokens.
> The chunk-major weight plane is no longer built when the padded plane is on (it was the second copy record
> [148](./148-pad48-plane-p0.md) measured), so the default also **drops ~29 % of the q8_0 weight footprint**.
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The flip

| knob | before | after |
|---|---|---|
| `mmq_q80_pad48` (`MINFER_MMQ_Q80_PAD48`) | off | **on** (opt-out with `=0`) |
| panel route (`MINFER_MMQ_Q80_PANEL`) | off | **on** (opt-out with `=0`) |

Both are still individually escapable, which matters for the two fallbacks:

- shapes whose `id` is not a whole number of 8-chunk super-blocks (`(id/32) % 8 != 0`) keep the native kernel —
  it reads the raw plane when no padded plane exists, so correctness never depends on the plane;
- `MINFER_MMQ_Q80_PAD48=0` restores the pre-#955 behaviour exactly (native kernel, chunk-major plane).

**The chunk-major weight plane is retired as a default**: the loader registers the padded plane *instead of* it
(record [149](./149-pad48-plane-p1.md)), so the device no longer holds both copies.

## 2. Measurements (default configuration, no env)

| metric | value |
|---|---:|
| `pp2048` | **15 835 tok/s** |
| `pp512` | 15 467 tok/s |
| `pp2048` vs llama (same session, 23 295) | **1.47×** |
| 40-token greedy vs the previous default | **byte-identical** |
| `cuda_prefill_mmq_parity` (default config) | **green** |

## 3. The bug the flip exposed: the plane map was keyed by a recyclable pointer

The first full-suite run at the new default failed **two** parities (`mmq_w80` and `gemm_w80`, both *raw* cases
with no plane of their own) with `1e7`-scale errors. The cause was not the kernel. `q80_pad48` was keyed by the
raw weight's **device pointer** alone, and a device pointer is recycled when a model is dropped. The suite loads
many models in one process, so a later weight landed on an address whose old padded plane was still in the map,
and `prefill_mmq` served the wrong plane for it.

The fix carries the shape in the value and validates it at the lookup: `q80_pad48_plane(wptr, od, id)` returns
a plane only when both dimensions match the registration. Both parities pass again at the default configuration,
and the full suite is green (see the run recorded with this PR).

This is a **default-flip-only** failure: with the plane opt-in, the collision needed an explicit flag on a
pointer that had already been used, which the suite never did.

## 4. The gates this flip had to clear

- parity at the **default** configuration (no env) — green;
- real-model greedy identity against the previous default — identical;
- the full CUDA suite (`scripts/cuda_test.sh`) — see the run recorded with this PR;
- the doc gates (links, anchors, env-var ledger, book build).

## 5. What changed for the user

A model loaded on CUDA with q8_0 weights now:
1. builds **one** padded weight plane instead of a raw + chunk-major pair (−29 % weight bytes, +41 % per plane);
2. runs prefill through the 128-row panel kernel when the shape allows;
3. produces *the same tokens* as before, with about **49 % less wall time** (1.95× the throughput) than
   the campaign's starting point (`pp2048` 8 129 → 15 835).

<- [151 · #955 P3: the q8_0 rescale drops the dmin term](./151-q80-rescale-dmv-free.md) · [Index](./index.md)
