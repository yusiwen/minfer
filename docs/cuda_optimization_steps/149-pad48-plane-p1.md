# 149 · #955 P1 — the padded plane is live and **bit-identical**: the native kernel reads it, and the bug was a swap

> **Result**: the 48-byte padded plane is wired end to end behind `MINFER_MMQ_Q80_PAD48` — registered instead of
> the chunk-major plane, read by the native kernel through a dedicated branch — and it is **bit-identical**:
> `cuda_prefill_mmq_parity` is green across its whole shape sweep (including `3584 × 3584 × 70`) with the padded
> case added as a third q8_0 weight, and the real 0.6B model's **40-token greedy output is byte-identical**
> between the two configs. No performance claim is made in this phase.
> The interesting part is the defect this phase found: `pack` **swapped** the payload and the scale instead of
> mirroring them, and the bijection test could not see it.
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What landed

- `CudaState::q80_pad48` (raw weight pointer → plane pointer), `register_weight_q80_pad48` and
  `q80_pad48_plane`; the plane is uploaded through `register_weight` like the chunk-major one, and the loader
  registers it **instead of** the chunk-major plane when the flag is on (both would double the holding record
  [148](./148-pad48-plane-p0.md) measured).
- `mmq_nt_kernel` gains a `wpad` parameter and a **dedicated padded reader** in the `TYPE == 0` staging branch
  (payload at offset 0, `d` at 32, plain `int` reads); the 34-byte path is byte-for-byte unchanged.
- The parity test registers a third q8_0 weight (`mmq_w80pad`) on the padded plane and asserts bit identity with
  the row-major raw case, so the padded plane is exercised by **every** shape in the sweep.

## 2. The defect, and why the gate missed it

A GGUF Q8_0 block is **`d`(2) + payload(32)**; a padded block is **payload(32) + `d`(2)**, so the halves
**swap ends**. `pack` copied `raw[0..32]` into the payload slot. That put the scale's two bytes at the payload's
start and the payload's last two bytes into the scale slot, producing an arbitrary f16 scale, i.e. the `1e7…1e8`
magnitudes the parity diff showed.

**The bijection test passed the whole time**, because it only proved a *permutation* — and a shift is a
permutation. P0's gate was incomplete, not wrong:

- `the_payload_and_the_scale_swap_ends` (new) pins the semantics: padded payload == `raw[2..34]`, padded
  scale == `raw[0..2]`.

Finding it took the two steps P0's plan promised. (1) Prove the CUDA translation unit really rebuilds when the
`.cu` changes; it does, because the archive stamp moves. Then (2) **copy the plane's first bytes back from the
device** (a temporary `minfer_peek_device`) and compare them with `pack`'s host output. They matched
byte-for-byte, which exonerated both the plane and the reader and pointed at the packer.

## 3. Evidence

| gate | result |
|---|---|
| `q80_pad48` unit tests | **6 passed** (bijection, mirror semantics, pad zero, round-trip, no aliasing, short input) |
| `cuda_prefill_mmq_parity`, padded case included, 8 shapes | **green** — including `3584 × 3584 × 70` |
| real 0.6B model, 40 greedy tokens, flag off vs on | **byte-identical** (only the t/s line differs) |
| 65/65 per-layer dumps | **not run**: the dump path produced no files for this backend invocation; the parity sweep plus the greedy identity are the stand-in, and this record says so rather than claiming it |

## 4. What P1 deliberately does not claim

No performance statement. The padded reader is a *transport* change and its speed is P2's question, with record
[141](./141-loop-step0-anchor.md)'s cycle anchors as the bar. Until then the flag is **off by default** and the
native kernel keeps its 34-byte path.

<- [148 · #955 P0: the 48-byte padded block](./148-pad48-plane-p0.md) · [Index](./index.md)
