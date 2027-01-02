# 161 · #977 P1 scoping — llama's activation side is **`block_q8_1_mmq`** (128-value transposed, f16 partial sums), and it does not fit our bit-identity gate

> **Result**: P1 was scoped as "switch pad40 (40 B) for `block_q8_1` (36 B)". Reading llama's source at
> `184f65360` shows that is not a 4-byte tweak: the MMQ kernel consumes **`block_q8_1_mmq`** — **128 values
> transposed** into one block whose **16-byte header holds a `half2` (scale, partial sum) per 32 values** — i.e.
> a new quantizer *and* a transpose, and its **partial sum is f16**. Our pad40 keeps that sum as an exact
> **int32**, which is what makes the prefill bit-identical. **So P1 cannot be bit-identical**: adopting llama's
> block means storing the sum in f16 (lossy), or keeping an int32 sum — which costs back the 4 bytes the change
> was meant to save (pad40 already is the smallest 4-byte-aligned block carrying scale + exact sum: 2 + 4 = 6 B
> header rounds to 8).
> **Date**: 2026-12-15. **Box**: `dgxspark`, llama.cpp source `184f65360`.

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
- the header is **4 × half2**: one f16 **scale** and one f16 **partial sum** per 32-value block;
- the data is **transposed** (128-value group): a layout change on the activation plane, not just a stride.

The title and Result state the verdict before the erratum: §3 retracts the q8_0 bit-identity loss, because the
q8_0 arm never reads the activation sum, and keeps the exact integer sum only for the K-quant `dmin`
correction.

## 2. Why our pad40 is 40 B, and why 36 B breaks the gate

| | llama `block_q8_1_mmq` | minfer pad40 |
|---|---|---|
| per-32-value bytes | **36** | 40 |
| scale | f16 | f16 |
| partial sum | **f16** (`ds4[i].y`) | **int32** (offset 36) |
| layout | 128-value transposed | per-token row-major / chunk-major |

The four bytes pad40 spends beyond 36 are 2 B of header alignment **plus** an exact **int32** sum instead of an
f16 one (an exact sum needs 4 B; with the f16 scale that is 6 B → 8 B aligned header → 40 B blocks).

**The prefill is bit-identical there because that sum is exact** (`sa_q[..] = (float)ssat[...]` in
`mmq_int8.cu`, and the parity reference computes the same integer sum). Storing it as f16 would round every
`da·sa·dmv` correction of the **K-quant arms** by one step. The sentence that used to follow ("the parity sweep
would fail") was not reproduced: the local probe in the erratum changed no parity maximum at all, and the q8_0
arm does not read the sum in the first place.

## 3. The decision P1 faces

> **Erratum (2026-12-15, [#977](https://github.com/yusiwen/minfer/issues/977)):** the "loss of bit-identity"
> premise above was **wrong for the q8_0 path**, and the comparison of the two sums was imprecise. Reading
> llama's source further (checked below) and simulating the f16 sum locally shows:
>
> - llama's `quantize_q8_1` writes `ds = make_half2(d, sum)` where `sum` is the **sum of the unquantized float
>   values**, while our pad40 stores the **exact integer sum of the quantized values** — different quantities.
> - llama's **q8_0** MMA dot reads only `d` (`__low2float(y_ds[...])`): the `s` half is consumed only by the
>   `dmin`-carrying types. Our wide kernel's Q80 arm likewise skips the `dmv` term (`if constexpr (!Q80)`), so the
>   activation sum is **unused for q8_0**.
> - Local probe: a temporary build that rounds the activation-sum product through f16 in the wide kernel gives
>   **identical parity maxima** (q8_0 3.814697e-06, q4_K 1.526e-05, q6_K 6.104e-05) and **identical greedy
>   output** (40 tokens).
>
> So **option B does not cost bit-identity for the q8_0 path**: a 36-byte activation block for q8_0 weights drops a
> field the kernel never reads, and stays exact. Only the K-quant arms' `dmin` correction depends on the sum at
> all — llama accepts an f16 float sum there, we keep an exact int sum. The corrected statement replaces "the
> prefill is no longer bit-identical" in sections 2 and 3 below.

### The corrected decision

| option | gain | cost |
|---|---|---|
| **B′ — 36-byte activation block for q8_0 weights, drop the sum the q8_0 arm never reads** | A bytes **−10 %** on the q8_0 path | **none on correctness** — the field is unused for q8_0; parity stays exact. K-quant arms keep pad40 |
| **B — llama's full `block_q8_1_mmq`** (f16 **float** partial sum, 128-value transpose) | the transpose (part of llama's locality) | the f16 sum differs from our exact int sum, but the q8_0 dot ignores it; only the K-quant `dmin` correction would move, and the measured parity maxima did not change |

The old table's "B costs bit-identity" is what this erratum retracts: **B′ is bit-identical for q8_0**, and llama's
`ds.y` is a different quantity (float sum) that its q8_0 kernel does not read either.

## 4. What P2/P3 can still do

P2 (raw 34-byte weights + `K_vram` tiling) and P3 (stream-K + fixup) do not touch the activation format and can
stay bit-identical. Their gates (L2 sectors ≤ 3.2 M, `pp2048` ≥ 18 000) remain valid. P1 is redefined as **B′**
above and keeps its exact-parity gate.

<- [160 · #977 P0: the reference for the stream-K rewrite, frozen](./160-q80-rewrite-p0-baseline.md) · [Index](./index.md)
