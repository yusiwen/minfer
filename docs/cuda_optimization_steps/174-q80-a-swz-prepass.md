# 174 · #977 lever B — the pre-swizzled activation prepass: **instructions −15.6 %, wall +8.3 %**, and the q8_0 GEMM now **beats llama's**

> **Result**: the panel arm's activation is quantized into the **exact `qa8`/`sda_q` shared-memory images**
> per (128-token block, k-tile) by a prepass kernel (`quantize_q8_0_a_swz`, the `q8_1_mmq` idea and the same
> pattern the q4_K NB path already uses). The kernel's A staging becomes a **linear 16-byte copy** — 4 `uint4`
> qs + 1 `uint4` sda per thread per k-tile, no address math, no per-element guards. `attn_q` instructions
> **23 967 744 → 20 234 240 (−15.6 %)**, cycles **598 605 → 562 887 (−6.0 %)**, `pp2048`
> **22 361 → 24 216 tok/s = 1.083×** (5 alternating rounds, two binaries). Against llama's same-session
> **23 295**, the q8_0 prefill GEMM is now **1.04× faster** (campaign start: 2.41× slower).
> **Date**: 2026-12-16. **Box**: `dgxspark`, default configuration, idle.

## 1. What changed

- `quantize_q8_0_a_swz` (CUDA, `mmvq_aquant.cu`): one thread per (token, chunk) block. It runs the same q8_0
  quantization math, but writes
  - the **swizzled qs slice** per (token block `tb`, k-tile `kt`): granule `(kd, r, h)` at
    `(kd·128 + (r & ~3))·32 + ((((r&3)<<1)+h) ^ ((r>>2)&7))·16` (the exact `qa8` XOR-swizzle),
  - the **sda slice** in the Q80 f32-scale layout (`(kd·128 + (r>>4)·8 + (r&7))·2 + ((r>>3)&1)`, f32 bits of
    `h2f(d)`, the same value record 167's staging wrote).
  Zero-fills the padding rows/chunks (partial token blocks).
- `mmq_raw_wide_nt_kernel`: new `q8s` argument; for `Q80` the A staging is a linear copy
  (`((tb·nktile + kt) · KDR·128·32/16)` granules qs + `KDR·128·8/16` granules sda). The K-quant arms keep the
  pad40 word staging (unchanged).
- `MmqCache` gains `qa_swz`/`key_swz`/`a_swz_key`; the panel arm calls `mmq_quantize_a_swz` (KDR = 4 or 8)
  instead of the pad36 quantize; the q8_0 KDR=4/8 kernels both use the copy staging.

## 2. Measurements (`attn_q`, same session)

| metric | master (4-slot) | pre-swizzled |
|---|---:|---:|
| instructions | **23 967 744** | **20 234 240 (−15.6 %)** |
| `Elapsed Cycles` | 598 605 | **562 887 (−6.0 %)** |
| issue active | 22.14 % | 20.97 % |
| occupancy / registers | 2 blocks / 128 | 2 blocks / 128 |

**Wall** (5 alternating rounds, two binaries): **22 361 → 24 216 tok/s = 1.0830×**.

Cross-shape (2 rounds each): `pp256` 14 150 → **15 597 (1.102×)**, `pp512` 21 354 → **23 615 (1.106×)**,
`pp1024` 24 084 → **25 662 (1.066×)**, `pp2048` 22 361 → 24 216 (1.083×). Qwen2.5-7B Q4_K_M `pp512`
**4 100 → 4 100** (the K-quant arms are untouched).

Bit-identical: `cuda_prefill_mmq_parity` green; full CUDA lib suite **664 passed / 0 failed / 21 ignored**.

## 3. Why this worked after lever A failed

Record [173](./173-q80-a48-uint4-negative.md) (lever A: 16-byte-aligned plane, same kernel-side swizzle) cut
instructions 11.9 % and lost (issue-active −2.5 pp). Lever B removes the **address math and the per-element
guards** from the kernel entirely: the copy loop has one linear index. The swizzle cost moves into the prepass,
which runs **once per (token, chunk)** instead of **once per (token, chunk, od-tile)** (16 od-tiles at
`attn_q`), so the work amortizes over the output rows. Measured: instructions −15.6 %, cycles −6.0 %, wall +8.3 %.

## 4. State

`pp2048` **24 216 tok/s** against llama's **23 295** → **0.962×** (we are 4 % faster); campaign start was
**2.41× slower**. #977's two levers of record 172 are both measured: A reverted (173), B kept (this record).

<- [173 · #977 lever A: the 16-byte-aligned activation payload (reverted)](./173-q80-a48-uint4-negative.md) · [Index](./index.md)
