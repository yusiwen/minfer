# 182 · #1013 — K-quant mode-2 skip-write window: strict per-node gate (defensive hardening)

> **Result**: mode 2 (the K-quant skip-write mode, `MINFER_MMQ_A_FUSE=2` / default) now skips a
> producer's f32 output only when that node's consumer group is the strict window: all direct
> consumers are CUDA Q4_K/Q6_K MatMuls in the immediately following nodes, their weights are
> registered, and the producer is not a graph output. A node outside the window falls back to
> mode 1, which writes the f32 output. Current full- and partial-offload Qwen2.5-7B Q4_K_M prefill
> graphs keep identical mode-2 kernel counts before/after (54 SwiGLU + 110 RMSNorm launches over
> two passes full-offload; 28 + 56 at 14 offloaded layers), and 155-token/20-token greedy output is
> identical; no current model shape was observed to violate the gate. The work is **defensive
> hardening**: no measured failure exists on the current model set.
> **Bar**: [#1013](https://github.com/yusiwen/minfer/issues/1013): the mode-2 map rejects a CPU
> consumer, a direct view-like consumer, a producer that is a graph output, and an interleaved
> non-MatMul node; dispatch falls back to mode 1 (f32 written) in those cases; normal K-quant
> `pp512` / 7B Q4_K_M remains green; no q8_0 regression. The existing `dead_write` refusal tests and
> mutation evidence stay in place. No performance bar is claimed.
> **Commit**: `bfa4c20`. **Date**: 2026-12-17. **Box**: `dgxspark` (aarch64, GB10, sm_121), idle.

## 1. Why the old proof was too loose

Record [55](./55-r52-skip-write-mode2.md) (r52) introduced mode 2: the fused RMSNorm/SwiGLU
producers emit only the transposed pad40_t plane and never write the f32 output, and the following
K-quant MatMuls read the plane through the `MmqCache`. The original safety argument said the only
consumers are "the immediately following consecutive plain MatMul groups". It relied on the MmqCache
clear rule plus the `dead_write` refusal as the backstop.

[#1013](https://github.com/yusiwen/minfer/issues/1013) found that the implemented gate did not
actually enforce that topology:

- `ComputeGraph::fused_a_is_transposed_only` uses `matmul_consumers`, which walks through up to two
  view-like nodes and reports only the MatMuls at the end of the chain. A direct `View`/`Reshape`
  consumer is invisible to it, and that node clears the `MmqCache` entry when it executes.
- `CudaBackend::set_fused_a_map` built `fused_a_transposed` from topology alone. It did not check
  the consumers' assigned backend, did not reject a producer that is itself a graph output, and did
  not require the MatMul group to be immediately following the producer.
- `CudaState::mmq_a_fuse_mode` tested only global conditions (`nb_bt_only`, MMQ gates, window
  readers, legacy prefill) and could not see those per-node facts.

The resulting holes are the ones the backstop cannot cover: a CPU consumer (cross-backend staging
reads the dead f32), a direct view-like consumer or an interleaved non-MatMul node (the cache was
cleared before the consumer re-quantizes), and a producer that is a graph output (an external f32
reader). Some paths are caught loudly by `dead_write`; others are not.

### 1.1 Audit of current model shapes

The question was whether any current model actually exercises a hole. It does not:

- **Topology audit.** `--dump-graph-json` for Qwen2.5-7B Q4_K_M (full-offload prefill, 515 nodes,
  19-token prompt) has **85** RMSNorm/SwiGLU producers (57 RMSNorm + 28 SwiGLU). All 85 have a
  direct, contiguous group of CUDA Q4_K/Q6_K MatMuls; none has a direct view-like consumer, a CPU
  consumer, an interleaved node, or is a graph output. (The JSON exporter describes a full-offload
  graph; partial offload was audited at runtime below.)
- **Runtime audit.** Nsight Systems (nsys) `pp512` kernel census for Qwen2.5-7B Q4_K_M, baseline
  (pre-change) vs candidate, over two passes:

  | configuration | `swiglu_quant_nw_f32_t` | `rms_norm_quant_nw_f32_t` | `quantize_q8_0_pad40_t` |
  |---|---:|---:|---:|
  | all 28 layers on CUDA | 54 / 54 | 110 / 110 | 56 / 56 |
  | 14 of 28 layers on CUDA | 28 / 28 | 56 / 56 | 28 / 28 |

  The mode-2 producer counts are identical in base and candidate. The strict map accepted every CUDA
  producer on both routes, and mode 2 was not silently downgraded.
- **Output identity.** 7B Q4_K_M, 155-token prompt, `--greedy --seed 42 -n 20 --n-ctx 512`: base and
  candidate outputs are identical modulo timing lines, for both all-on-CUDA and 14-layer offload.
  Qwen3-0.6B Q8_0, 134-token prompt / 40 tokens: identical too (q8 path untouched).
- **Timing sanity.** A short 4-round alternating `pp512` A/B read median 4 134.1 → 4 117.7 tok/s
  (−0.40 %), inside the per-run spread. With the mode-2 census identical, this is noise, not a
  claimed regression. No performance bar applies to this hardening.

## 2. Design

### 2.1 Two sets, not one

`fused_a_transposed` remains the loose mode-1 set (the #878 query). Mode 1 writes the f32 output, so
a CPU consumer, a view-like node or an interleaved node can read it safely. `fused_a_kquant_skip`
is a new strict subset used **only** for the mode-2 skip decision:

| condition | check | why |
|---|---|---|
| producer | in `fused_a_transposed` and **not** a graph output | no external f32 reader |
| group | `direct_matmul_consumer_window(id)` returns `Some` | every direct consumer is a plain MatMul and they are the immediately following nodes |
| backend | every consumer is `Backend::CUDA` | a CPU consumer crosses a staging boundary that reads the f32 |
| op | `MatMul { transpose_b: false }` | a transposed-B consumer is not the NB-BT transposed-A path |
| weight | `Q4_K` or `Q6_K`, with `in_dim % 256 == 0`, registered pointer | the mode-2 producer's plane is consumed only by the NB-BT paths; Q5_K/other types can drop to native/f32 paths, and unregistered weights cannot run the NB path |

The weight-type/readiness checks mirror the q8_0 strict map's pad48-plane readiness. `set_fused_a_map`
computes both maps in `alloc_graph`, after weights are registered.

### 2.2 Per-node effective mode and the ladder

`CudaBackend::kquant_producer_mode(node)` is the effective mode for the two producer arms:

- 0 when global `mmq_a_fuse_mode()` is 0 or the loose `fused_a_ok` is false;
- 2 only when global mode is 2 **and** the node is in `fused_a_kquant_skip`;
- 1 otherwise.

Both `Op::SwiGLU` and `Op::RmsNorm` dispatch through this method. A mode-2 node tries the `_nw`
producer. If it fails (e.g. plane OOM), the existing mode-1 `*_quant` producer runs. A node rejected
by the strict window goes directly to mode 1 and writes the f32 output. Mode 0, the q8_0 branch,
and the fused-A mode-1 behavior are unchanged.

The `dead_write` cache guards stay exactly as they were: the strict map removes the known
topology/backend holes, and a same-window miss that the map did not anticipate still refuses loudly.

## 3. Tests and evidence

### 3.1 New/updated tests

- `graph::tests::direct_matmul_consumer_window_requires_a_contiguous_matmul_group` (extended, no new
  CPU test count): contiguous Q4_K/Q6_K group and a direct View consumer that the loose query walks
  through while the strict query rejects.
- `graph::cuda_backend::tests::kquant_skip::kquant_skip_map_requires_direct_contiguous_cuda_ready_consumers`:
  good RMSNorm/SwiGLU windows. CPU consumer, direct View, producer graph output, interleaved
  non-MatMul, Q5_K consumer, unregistered weight, and transposed-B consumer all stay in the loose
  mode-1 set but leave the strict set. The per-node mode is 2 for the good window and 1 for every
  rejected shape.
- `graph::cuda_backend::tests::kquant_skip::kquant_dispatch_falls_back_to_mode1_outside_the_strict_window`:
  executes the producer with a sentinel f32 output. The good window leaves the sentinel untouched
  (skip), the four rejected shapes overwrite it (mode-1 fallback), and the mode-1 control overwrites
  it for the good shape too.
- `cuda::methods::tests::kquant_skip_write_hosts_record_dead_write_and_leave_f32`: the K-quant
  `rms_norm_quant_nw` / `swiglu_quant_nw` wrappers leave the f32 sentinel untouched, record
  `dead_write=true` with the transposed plane, and serve the intended consumer hit. They refuse a
  different-key miss and the native path. The existing q8_0 dead-write tests remain.

Three new CUDA-gated tests; CPU/macOS counts are unchanged. Full CUDA suite:
engine lib **680 / 0 / 22**; all targets **894 / 0 / 63** (was 677 / 22 and 891 / 63).

### 3.2 Mutation evidence

All four mutations were applied to the real code, the targeted gate was run, and the pristine file
was restored:

| mutation | observed failure |
|---|---|
| replace `fused_a_kquant_skip` with `fused_a_transposed.clone()` | map test: `CpuConsumer: strict map must reject` |
| bypass `kquant_skip_consumer_ready` (all consumers ready) | map test: `CpuConsumer: strict map must reject` |
| ignore the strict map in `kquant_producer_mode` | dispatch test: `CpuConsumer: effective RMSNorm mode` left 2 / right 1 |
| record the K-quant `_nw` cache entry with `dead_write=false` | host test: `assertion failed: c.active && c.transposed && c.dead_write` |

### 3.3 Static and gate checks

`cargo fmt --all --check`; `cargo check` for `--no-default-features`, `--features observe`, and the
CLI package; `cargo build --release --features cuda --examples`;
`scripts/check_cuda_launch_returns.py --check-fixture` (159 sites, no kernel changes);
`scripts/check_source_layout.py`; `scripts/check_dead_code_oracle.py --config cuda` and `--config cpu`
(both PASS); and the documentation gates (links, anchors, drift, pins, book) are green.

## 4. Scope, limits, follow-ups

- This is **defensive hardening**, not a fix for an observed wrong answer: no current model shape
  was found to violate the window. The audit covers Qwen2.5-7B Q4_K_M (the acceptance model) and
  the other current q8_0/Q4_K_M smoke models; exotic graphs remain covered by the map and its tests.
- The two real mode-2 test gates are device-local (`dgxspark`, GB10); CI has no GPU and compiles the
  harness. No performance bar is claimed; the mode-2 kernel census and greedy identity are the
  regression evidence.
- While auditing, a separate gate gap was found and filed as
  [#1017](https://github.com/yusiwen/minfer/issues/1017). With `MINFER_MMQ_RAW_KD=4` the mode-2
  global gate remained enabled while the Q4_K NB consumer path dropped to native quantize, which
  the `dead_write` guard refused loudly. It was fixed separately by gating mode 2 on
  `mmq_raw_kd == 8` (the Q4_K NB consumer prerequisite). That fix is independent of this window.

<- [181 · #1006: the q8_0 producers skip the f32 output](./181-q80-skip-f32.md) · [Index](./index.md)
