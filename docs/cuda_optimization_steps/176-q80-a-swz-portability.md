# 176 · #977 lever B — portability: the pre-swizzled prepass is **not GB10-specific**

> **Result**: nothing in record [174](./174-q80-a-swz-prepass.md)'s change is tied to GB10 (sm_121). The prepass is
> plain CUDA (16-byte loads/stores, `rintf`, half conversions; no TMA, no WGMMA, no FP4, no descriptor) and the
> layout it writes is **the kernel's own software XOR swizzle**, not a hardware property. It runs wherever the
> wide panel kernel runs — the kernel is guarded `#if __CUDA_ARCH__ >= 800` (the `mma.sync` int8 + `ldmatrix`
> floor), and the build already emits SASS for sm_70…sm_121 plus a PTX fallback. What *is* device-dependent are
> the surrounding decisions (KDR selection, the 2-block occupancy outcome), both runtime-selected and unchanged
> by this record.
> **Date**: 2026-12-16.

## 1. What the change uses

| element | GB10-specific? | why |
|---|---|---|
| prepass quantization (amax, `rintf`, half round-trip) | no | standard CUDA math; no arch guard, compiles for every target |
| `uint4` 16-byte loads/stores (prepass + kernel copy staging) | no | 16-byte alignment is our own plane geometry (swizzle granules are 16 B by design) |
| the XOR swizzle `(((r&3)<<1)+h) ^ ((r>>2)&7)` | no | **our kernel's shared-memory layout choice** (bank-conflict avoidance), identical on any GPU |
| `mma.sync.aligned.m16n8k32.s8` + `ldmatrix` | no (but sm_80+) | the wide kernel is `#if __CUDA_ARCH__ >= 800`; the prepass never runs on a card where the kernel cannot |
| `KDR = 4` vs `8` slice geometry | per-device **value**, device-agnostic **code** | chosen at init from the device's smem cap (`mmq_config::pick_kd`); the prepass takes KDR as a parameter, parity is green at both |
| 2 blocks/SM (record 169/171) | depends on the card's smem/registers | 49 152 B/block × 2 = 98 304 B and 256 × 128 × 2 = 65 536 registers: fits any sm_80+ GPU with ≥ 98 KB smem/SM (A100 164 KB, H100 228 KB, Ada/Ampere 128 KB); below that the launcher's runtime opt-in check simply does not get the second block — the prepass is unaffected |

## 2. What would be lost on a different GPU

Only the **size** of the win is device-specific. On a card whose L1/LSU latency mix differs from GB10, the staging
instruction share (the 24 % that made the lever pay here) can be a smaller or larger fraction. The mechanism is
structural: remove per-word address math and per-element guards from the staging by pre-arranging the plane once
per (token, chunk).

## 3. Not measured here

No second NVIDIA GPU was available on this box, so the cross-device performance numbers are not claimed. Only
the code-level portability above is claimed: plain CUDA, no arch-specific intrinsics, runtime-checked limits.

<- [175 · #977 lever B scope check](./175-q80-a-swz-scope.md) · [Index](./index.md)
