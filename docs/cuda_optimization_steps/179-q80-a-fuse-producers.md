# 179 · #1002 — the q8_0 activation prepass fuses into RMSNorm and SwiGLU: pp2048 **+5.8 %**, prepass launches **−75 %**

> **Result**: the q8_0 prefill's standalone `quantize_q8_0_a_swz` prepass is gone for the RMSNorm and
> SwiGLU producers. Their new fused kernels write record 174's `qa8`/`sda` plane and the f32 output in
> one pass, and the q8_0 panel GEMM hits the `MmqCache` entry instead of launching the prepass.
> Same-session alternating `pp2048` on Qwen3-0.6B Q8_0: **24 170 → 25 561 tok/s = 1.0575× (+5.8 %)**
> (5 rounds). Over two prefill passes `quantize_q8_0_a_swz` launches fell **220 → 56** (110 → 28 per
> pass; the surviving 28 are the attention-output class); the new **110 RMSNorm + 54 SwiGLU** launches
> replace both the old producer launches and the prepass. The attention-output producer is handed
> off to [#1005](https://github.com/yusiwen/minfer/issues/1005); skipping the f32 write is handed off
> to [#1006](https://github.com/yusiwen/minfer/issues/1006).
> **Bar**: [#1002](https://github.com/yusiwen/minfer/issues/1002) (opened 2026-12-16): bit-identical
> (`cuda_prefill_mmq_parity` + the 40-token greedy check) and the full CUDA lib suite green;
> `pp2048` ≥ +3 % over 24 216 (84.6 ms); `pp512` / `pp1024` / 7B Q8_0 not regressing, K-quant
> unchanged. **MET** — 25 561 tok/s, 666 passed / 0 failed / 21 ignored in the engine lib (880 passed
> in all test targets), cross-cell table in §5.
> **Commit**: `73947b8`. **Date**: 2026-12-16. **Box**: `dgxspark`, default configuration, idle.

## 1. Background — where things stood

Record [174](./174-q80-a-swz-prepass.md) made the q8_0 prefill GEMM fast by moving the activation
quantization *out* of the GEMM. `quantize_q8_0_a_swz` writes the exact swizzled `qa8`/`sda` shared-memory
images per (128-token block, k-tile), and the panel kernel's A staging becomes a linear 16-byte copy.
That lever took `pp2048` from 22 361 to 24 216 tok/s (1.083×, record 174) and the q8_0 prefill GEMM to
0.962× of llama.cpp's.

Record [178](./178-q80-prepass-cost.md) then priced the new prepass: 330 launches across 3 passes
(4 per layer), 36.18 ms of `gpu__time_duration.sum` at ncu's locked clocks, or **12.06 ms per pass**,
which is 14.3 % of the 84.6 ms wall. The kernel is memory-bound on the f32 activation read (4 B per value in,
1 B per value out plus the f32 scale plane). The producer had already written that f32 activation;
the prepass read it back only to quantize it. That is the fusion opportunity #1002 names.

The prefill producers are three:

| matmul input | producer | fused before #1002? |
|---|---|---|
| q/k/v and gate/up inputs | RMSNorm | no for q8_0 (the existing fused path writes the pad40_t plane for K-quants) |
| `attn_o` input | attention output | no |
| `down` input | SwiGLU | no for q8_0 |

The existing producer fusion (`rms_norm_quant` / `swiglu_quant`, records 54/55) writes the
**64-token, pad40_t** transposed plane and is gated by `fused_a_is_transposed_only` to K-quant
consumers. The q8_0 panel reads the **128-token, KDR k-tile, pre-swizzled** plane (record 174).
The two layouts are not interchangeable, so #1002 needed a separate q8_0 producer arm rather than
a widened K-quant gate.

## 2. Principle — what the fusion removes

For one activation value, the old pipeline moves:

```
producer -> f32 (4 B) -> global memory -> quantize_q8_0_a_swz -> qa8 (1 B) + sda (4 B / 32 values) -> global
                                                            panel GEMM -> qa8 / sda
```

The new mode-1 pipeline moves:

```
producer -> f32 (4 B) + qa8 (1 B) + sda (4 B / 32 values) -> global -> panel GEMM
```

The f32 **read** (4 B per value) and the prepass launch disappear. The plane is written anyway, but by
the producer that already has the value in registers. The extra arithmetic is the amax reduction and
the `rintf`/clamp/byte-pack the prepass already did. The f32 output is still written because it is the
safe fallback for a consumer that does not take the panel arm and for the K-quant/other paths; #1006
tracks removing that write once a per-node panel proof exists. At `pp2048` one pass is 84.6 ms at the
record-178 baseline; the same-session measurement removes 4.6 ms.

The producer must emit more than 64-token-block data: record 174's layout groups **128 token rows**
and `KDR` (4 or 8) k-chunks per k-tile, with the f32 bits of `h2f(f16(d))` in the `sda` plane. The
existing K-quant producer cannot write that shape; `rms_norm_quant_swz` and `swiglu_quant_swz` do.

## 3. Implementation

### 3.1 A separate all-q8_0 consumer gate

`ComputeGraph::fused_a_is_q80_only` is the q8_0 dual of record [#878](https://github.com/yusiwen/minfer/issues/878)'s
`fused_a_is_transposed_only`: every consumer of the producer's output must be a MatMul whose weight type is
`Q8_0`, after the query walks the same view/reshape/permute ops the existing query walks. A mixed consumer
group (one q4_K and one q8_0 MatMul) is not fused by either arm, because no single plane serves both. The
CUDA backend stores the result in `fused_a_q80` beside `fused_a_transposed`. The execute path only
calls the q8_0 producer when `mmq_q80_swz_fusion_enabled()` is true (MMQ active, A-fuse requested,
`MINFER_MMQ_Q80_PAD48` on, panel route not disabled).

```rust
// src/graph/cuda_backend.rs — the q8_0 sibling of the K-quant path
let q80_fuse_ok =
    self.fused_a_q80_ok(node.id) && self.state.mmq_q80_swz_fusion_enabled();
if dim > 0 && n == dim * rows && rows >= 16 && dim % 256 == 0 && q80_fuse_ok {
    if self
        .state
        .swiglu_quant_swz(
            self.ptr_of_ref(in_bufs[0])?,
            self.ptr_of_ref(in_bufs[1])?,
            self.ptr_of_ref(out_buf)?,
            dim,
            rows,
        )
        .is_ok()
    {
        return Ok(());
    }
}
```

The same shape gates apply as for the K-quant producers: `rows >= 16` keeps the decode/capture path
off the prefill kernel, and `dim % 256 == 0` matches the panel arm's `nchunk % 8` requirement. The
producer writes the f32 output first (or only) and records the plane in the `MmqCache` keyed on that
output pointer. The following panel GEMM's `mmq_quantize_a_swz` finds the entry and skips the
prepass launch. The cache window rules are unchanged: a non-MatMul node clears the entry, and a
reallocated scratch pointer fails the `qa8`/`sda` pointer check and re-quantizes.

### 3.2 The producer kernels

`rms_norm_quant_swz` uses one warp per token row. It reproduces `rms_norm`'s sum-of-squares order and
`xv * scale * wv` expression bit-for-bit, and quantizes each 32-value chunk with the 8-lane group
that holds it. One lane per chunk writes the f32 scale plane. `swiglu_quant_swz` is the one-block-per-row
counterpart: the 8-lane group holds one 32-value chunk of `silu(gate) * up`, and padded token rows
are zero-filled exactly as `quantize_q8_0_a_swz` does. `d % 256 == 0` makes the chunk count an exact
multiple of both KDR values, so no partially padded k-tile is emitted.

```cpp
// src/cuda/kernels/mmvq_aquant.cu — the fused RMSNorm epilogue
const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * d);
float ss = 0.0f;
for (int i = lane; i < d4; i += WARP) {
    float4 v = x4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
}
ss = warp_reduce_sum(ss);
const float scale = rsqrtf(ss / (float)d + eps);
// ... per 8-lane group (one 32-value chunk):
const int q0 = max(-128, min(127, int(rintf(v0 * di))));
const int q1 = max(-128, min(127, int(rintf(v1 * di))));
const int q2 = max(-128, min(127, int(rintf(v2 * di))));
const int q3 = max(-128, min(127, int(rintf(v3 * di))));
const uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                 | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                 | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                 | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
const int sw = ((((r & 3) << 1) + (u >> 2)) ^ swizzle_x);
*reinterpret_cast<uint32_t*>(yq + qbase + (size_t)sw * 16
                             + (size_t)(u & 3) * 4) = p;
if (u == 0) {
    ys[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
}
```

The host wrappers `rms_norm_quant_swz` / `swiglu_quant_swz` allocate the exact record-174 plane sizes
(`ntb * nktile * KDR * 128 * 32` for qs and `... * 8` for sda) from the existing per-stream scratch and
call `record_mmq_cache_swz`. The new cache record sets `qa_swz`, `key_swz`, `a_swz_key` and
`dead_write = false`. It deliberately leaves the K-quant `transposed` flag alone.

### 3.3 Pitfalls

- **The bit-identity test was initially vacuous for RMSNorm.** Its first version enqueued the RMSNorm
  pair and then the SwiGLU pair into the *same* plane buffers before reading either. SwiGLU overwrote
  the RMSNorm bytes, so a mutated RMSNorm scale passed. The mutation test caught this: changing
  `ys[sidx]` to store the unrounded `dsc` did not fail the gate. The test now allocates separate
  buffers for the two producers (and still verifies padded rows). The same mutation then fails at
  `RMSNorm sda plane (kdr=4): first difference at 0` and the reverted kernel passes.
- **The scale plane stores the f16-rounded scale.** The quantizer uses the unrounded `d` as its
  divisor, but the `sda` plane stores `h2f(f16(d))` as f32 bits (record 174's layout, and record
  [167](./167-q80-a-scale-f32.md)'s in-kernel staging). Writing the unrounded scale is a real,
  one-line mutation that the test detects.
- **The launch-site audit sees every new `<<<`.** The two new kernels add two sites to
  `tests/fixtures/cuda_launch_sites.tsv`, and the static audit, the fixture check, and the driver
  entries cover both; no header gained a launch site. The optional `#162` forced-failure device gate is
  red at this record on a pre-existing wide-arm site-token mismatch
  ([#1007](https://github.com/yusiwen/minfer/issues/1007)), independent of this change. The claim
  here is the source audit plus fixture check, not that device gate. #1007 later fixed it; both the
  #162 and #147 wide-token gates are green on current master.

## 4. Verification

- **Device tests** (`src/cuda/methods/tests.rs`, CUDA-only): `q80_swz_fused_producers_match_the_standalone_prepass`
  runs KDR 4 and 8, `n = 131` (partial 128-token block plus padded rows), and compares the f32 output
  bit-for-bit and the `qa8`/`sda` planes byte-for-byte against the plain producer plus
  `quantize_q8_0_a_swz`. `q80_swz_fused_producers_record_the_panel_cache` inspects the `MmqCache`
  record, overwrites the first 16 plane bytes with a sentinel, calls `mmq_quantize_a_swz`, and asserts
  the sentinel survives (the prepass did not launch) for both producers.
- **Mutation evidence**: the unrounded-scale mutation described in §3.3 failed
  `q80_swz_fused_producers_match_the_standalone_prepass` for both KDR values; the reverted tree passes
  the targeted test again.
- **Correctness gates**: `cuda_prefill_mmq_parity` is green. A 134-token prompt (crosses the 128-token
  producer block) with `--greedy --seed 42 -n 40 --n-ctx 4096` produced the same 40-token stream as
  the baseline binary on both binaries; only timing lines differ. The full CUDA suite via
  `scripts/cuda_test.sh` is **666 passed / 0 failed / 21 ignored** in the engine lib and **880 passed /
  0 failed / 62 ignored** across all test targets.
- **Launch census** (`nsys`, `bench -p 2048 -n 0 -r 1`, two prefill passes):

  | kernel | baseline | fused |
  |---|---:|---:|
  | `quantize_q8_0_a_swz` | 220 | 56 |
  | `rms_norm_quant_swz` | — | 110 |
  | `swiglu_quant_swz` | — | 54 |

  Per pass the standalone prepass goes from 110 launches to 28. All 28 remaining launches are the
  attention-output class. The 110 + 54 new launches replace both the old producer launches and the
  removed prepass launches.
- **Launch-site and layout gates**: `scripts/check_cuda_launch_returns.py --check-fixture` reports all
  146 sites. `cargo fmt`, `cargo check --features cuda --lib --tests`, and the doc gates are run in the
  PR. The optional `#162` device gate was red at this record on the pre-existing
  [#1007](https://github.com/yusiwen/minfer/issues/1007), so this record does not claim that gate;
  #1007 later fixed it (the two new sites were reached and passed before the stale wide-arm site).

## 5. Results

Same-session `pp2048`, Qwen3-0.6B Q8_0, default configuration, 5 alternating rounds
(`bench -p 2048 -n 8 -r 3`, medians):

| | base | fused | ratio |
|---|---:|---:|---:|
| `pp2048` | 24 170 tok/s | **25 561 tok/s** | **1.0575×** |
| `tg8` | 155.76 tok/s | 155.38 tok/s | 0.998× (noise) |

Record 178's pre-registered bar was ≥ 24 943 tok/s (24 216 × 1.03); the fused median is 25 561
(+5.8 % over the 24 170 same-session base, +5.6 % over the 24 216 record baseline).

Cross-cells (same protocol, medians; `-n 8 -r 3`):

| cell | base | fused | ratio |
|---|---:|---:|---:|
| 0.6B Q8_0 `pp512` (3 rounds) | 23 486 | 23 934 | +1.9 % |
| 0.6B Q8_0 `pp1024` (8 rounds) | 25 610 | 25 667 | +0.2 % (flat; the first 3-round block read 0.993× and was extended) |
| 7B Q8_0 `pp512` (3 rounds) | 3 362 | 3 471 | +3.3 % |
| 7B Q4_K_M `pp512` (3 rounds) | 4 127 | 4 119 | 0.998× (flat; K-quant path untouched) |

The kernel-time census agrees with the wall: over two prefill passes the affected producer/prepass
kernels sum to **47.89 ms → 38.94 ms** in nsys, a **4.47 ms per pass** reduction against the measured
**4.61 ms per pass** wall saving. The ncu figure in record 178 (12.06 ms per pass) is at locked clocks;
the free-clock nsys sum for the same prepass is 7.81 ms per pass. That is why the result is stated as
a same-session wall ratio and a launch count rather than as a percentage of record 178's ncu total.
The remaining attention prepass is 1.41 ms per pass in the free-clock nsys census and is #1005's
baseline.

## 6. Lessons

1. **A pre-swizzled plane is a layout contract, not a free optimization.** Its token-block and
   k-tile geometry is producer-specific; reusing the K-quant producer would have written the wrong
   plane. A separate consumer query kept the K-quant skip-write path intact.
2. **Mode 1 is the safe first landing.** Writing the f32 output plus the plane removes the prepass
   read and launch and needs no window-safety proof; the skip-f32 follow-up (#1006) can then be
   measured separately with its own fallback proof.
3. **Free-clock launch counts and same-session walls are the evidence.** ncu's clock-locked totals
   overstate the prepass's share of a free-clock run; the launch census and the alternating A/B are
   what the bar can be tested against.
4. **Test the path the mutation reaches.** Shared test buffers made an RMSNorm mutation invisible;
   distinct buffers and a pre-registered mutation turned a passing test into a real gate.

<- [178 · #977 follow-up: the activation prepass costs ≈12 ms per prefill (14.3 %)](./178-q80-prepass-cost.md) · [Index](./index.md) · [180 · #1005: the attention-output prepass fuses into the FA prefill](./180-q80-attn-output-fusion.md) ->
