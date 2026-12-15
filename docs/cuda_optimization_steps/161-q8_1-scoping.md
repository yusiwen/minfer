# 161 · #977 P1 scoping — llama's activation side is **`block_q8_1_mmq`** (128-value transposed, f16 partial sums), and it does not fit our bit-identity gate

> **Result**: P1 was scoped as "switch pad40 (40 B) for `block_q8_1` (36 B)". Reading llama's source at
> `184f65360` shows that is not a 4-byte tweak: the MMQ kernel consumes **`block_q8_1_mmq`** — **128 values
> transposed** into one block whose **16-byte header holds a `half2` (scale, partial sum) per 32 values** — i.e.
> a new quantizer *and* a transpose, and its **partial sum is f16**. Our pad40 keeps that sum as an exact
> **int32**, which is what makes the prefill bit-identical. **So P1 cannot be bit-identical**: adopting llama's
> block means storing the sum in f16 (lossy), or keeping an int32 sum — which costs back the 4 bytes the change
> was meant to save (pad40 already is the smallest 4-byte-aligned block carrying scale + exact sum: 2 + 4 = 6 B
> header rounds to 8).
> **Date**: 2025-12-15. **Box**: `dgxspark`, llama.cpp `184f65360`.

## 1. What llama's activation side really is (`mmq.cuh:27-56`)

```c
struct block_q8_1_mmq {
    // y grouped as blocks of 128 values, then TRANSPOSED so the tile copies straight to smem;
    // 16-byte padding avoids bank conflicts and carries the scales + partial sums
    union { float d4[4]; half2 ds4[4]; half d2s6[8]; };
    int8_t qs[QK8_1_MMQ];          // QK8_1_MMQ = 128
};
static_assert(sizeof(block_q8_1_mmq) == QK8_1_MMQ + 4*sizeof(half2));
static_assert(sizeof(block_q8_1_mmq) == 4*sizeof(block_q8_1));
```

- **144 bytes per 128 values** = 36 B per 32 values (the 36-vs-40 figure);
- the header is **4 × half2**: per 32-value block one f16 **scale** and one f16 **partial sum**;
- the data is **transposed** (128-value group) — a layout change on the activation plane, not just a stride.

## 2. Why our pad40 is 40 B, and why 36 B breaks the gate

| | llama `block_q8_1_mmq` | minfer pad40 |
|---|---|---|
| per-32-value bytes | **36** | 40 |
| scale | f16 | f16 |
| partial sum | **f16** (`ds4[i].y`) | **int32** (offset 36) |
| layout | 128-value transposed | per-token row-major / chunk-major |

The four bytes pad40 spends beyond 36 are: 2 B of header alignment **plus** an exact **int32** sum instead of an
f16 one (an exact sum needs 4 B; with the f16 scale that is 6 B → 8 B aligned header → 40 B blocks).

**The prefill is bit-identical because that sum is exact** (`sa_q[..] = (float)ssat[...]` in
`mmq_int8.cu`, and the parity reference computes the same integer sum). Storing it as f16 — as llama does —
changes every `da·sa·dmv` correction by a rounding step: the parity sweep would fail, and the "bit-identical"
gate that every step of this campaign has held to would no longer apply to this path.

## 3. The decision P1 faces

| option | gain | cost |
|---|---|---|
| **A — keep bit identity, skip P1** | none on the A side (40 B stays) | the rewrite proceeds at P2/P3 with pad40; the 1.11× A-side block ratio stays |
| **B — adopt `block_q8_1_mmq`** (36 B, transposed, f16 sums) | A bytes **−10 %**, plus the transposed tile (part of llama's locality) | **the prefill is no longer bit-identical**; the parity gate must become a tolerance gate, and the campaign's byte-identity promise for q8_0 prefill is retired |

Option B is the one llama took; option A is the one this repo's gates currently demand. It is an **owner
decision**, not a measurement — hence this record and the question on the ticket rather than a silent choice.

## 4. What P2/P3 can still do under option A

P2 (raw 34-byte weights + `K_vram` tiling) and P3 (stream-K + fixup) do not touch the activation format and can
stay bit-identical. Their gates (L2 sectors ≤ 3.2 M, `pp2048` ≥ 18 000) remain valid.

<- [160 · #977 P0: the reference for the stream-K rewrite, frozen](./160-q80-rewrite-p0-baseline.md) · [Index](./index.md)
