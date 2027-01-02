# 128 — #878 step 4: the fused-A producer is consumer-gated, and the chunk-major planes are the default (LANDED)

> **Result**: `Op::RmsNorm` / `Op::SwiGLU` run the fused A producer only when **every consumer reads
> the transposed `_t` plane** (a K-quant GEMM). A q8_0 GEMM keeps the f32 write and the native
> quantize, so the chunk-major A scratch no longer needs the `A_FUSE=0` condition: one knob,
> default **on** (`MINFER_MMQ_Q80_KMAJOR=0` turns it off). Quiet box, three alternating rounds:
> `pp2048` f16 **8 990.4 → 9 541.6 tok/s (1.0613×)**, 65/65 dump files bit-identical. The plane costs
> **+100% of the q8_0 weight bytes**, still behind `plane_budget_ok`.
> **Date**: 2026-12-02. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0),
> idle.

## 1. Why the producer had to become consumer-gated

Record [127](./127-q80-gemm-a-chunk-major.md) landed the chunk-major A scratch under a two-knob
recipe: `MINFER_MMQ_Q80_KMAJOR=1` **and** `MINFER_MMQ_A_FUSE=0`. The reason was the fused A producer:
the `RmsNorm` / `SwiGLU` epilogue that writes the quantized plane and skips the f32 write still wrote
the *transposed* `_t` planes, which cannot feed a chunk-major native scratch. With a fused producer in
the graph the native scratch was not the source of truth, so a quantize-cache layout mismatch would
re-quantize a dead f32 buffer (record 127 §1, trap 2).

For a q8_0 GEMM that fusion was **net negative anyway**: it saves a launch and costs the GEMM its
coalesced staging (record 127 §3 read 8 448.8 tok/s for the shipped default against 9 317.8 with the
A-cm scratch). So the right fix is to fuse only where the consumer can use what the fusion writes.

## 2. Principle — the consumer decides

A fused A producer writes the transposed `_t` plane, which is exactly what the K-quant (Q4_K / Q5_K /
Q6_K) MMQ staging reads. A q8_0 GEMM's chunk-major staging reads the **native** pad40 scratch, which
only the standalone quantize writes. So a producer node may fuse only when **every** consumer of that
node is a MatMul reading the transposed plane.

That is a property of the graph's topology, not of the runtime state, so it is decided once per graph.
The execute path has no graph handle, so the answer is computed in `GraphAllocator::alloc_graph` (which
holds the graph) and carried onto `CudaBackend` as inert data. Metal has no quantized-A producer to
fuse, so the decision is CUDA-only.

## 3. What changed

- `ComputeGraph::fused_a_is_transposed_only(node)` answers the topology question.
  `GraphAllocator::alloc_graph` calls `CudaBackend::set_fused_a_map(graph)` once per graph, keeping
  only the `RmsNorm` / `SwiGLU` nodes whose consumers are all transposed-plane MatMuls.
- `CudaBackend::fused_a_ok(node)` replaces the previous mode check at the producer's dispatch.
- `src/config.rs`: `mmq_q80_kmajor` (`MINFER_MMQ_Q80_KMAJOR`) is **on unless `0`**. The chunk-major
  weight-plane registration stays behind `plane_budget_ok`, so a device that cannot afford the extra
  +100% of the q8_0 weight bytes keeps the raw layout.
- `src/cuda/methods/prefill_mmq.rs`: the `a_cm` condition drops `mmq_a_fuse_mode() == 0` — the native
  quantize owns the scratch by construction now.

## 4. Measurement (quiet box, `bench -p 2048 -n 8 -r 3`, f16 KV, three alternating rounds)

| | before | after | |
|---|---:|---:|---|
| `pp2048` f16 | 8 990.4 tok/s (8 612 / 8 990 / 9 003) | **9 541.6 tok/s** (9 455 / 9 542 / 9 674) | **1.0613×** |

The two ranges do not overlap. Bit-identical: **65/65** dump files, with the same-binary determinism
control run first.

## 5. Gates and cost

- `scripts/cuda_test.sh`: **868 / 0 / 62**.
- 65/65 dump files identical (same-binary control first).
- Cost: +100% of the q8_0 weight bytes for the chunk-major plane, behind `plane_budget_ok`.

<- [127 · #871 step 5: the chunk-major A scratch](./127-q80-gemm-a-chunk-major.md) · [Index](./index.md) · [129 →](./129-mmq-kd4-occupancy.md)
