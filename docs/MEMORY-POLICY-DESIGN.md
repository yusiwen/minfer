# Memory Policy — accounting and layer offload

**Scope.** How much memory a backend may use, when the refusal happens, and how the layer
offload plan is resolved. Both sections are decisions (E4, E5) whose per-ticket records are in
[`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md) §7.

`AGENTS.md` states each rule below as a one-line invariant and links here for the elaboration.

## 1. Account before allocating (E4)

13. **Memory is accounted before it is allocated, and the length contract lives in the `BufRef` (E4).** `alloc_in_pool` is fallible: `weights (Backend::weights_bytes) + pooled + this allocation at its size class` is checked against the backend's budget *before* the pool is asked for anything. The refusal names the numbers (weights / pooled / request / budget, in MiB).

The default budget is the backend's own answer. It is resolved from an explicit `allocplan::DeviceMemory` outcome (`Reported` / `QueryFailed` / `NoDevice`) through the pure `allocplan::budget_decision_accounted`, and `Backend::reported_free_is_remaining()` selects how `Reported` is read. A **failed** query is not a zero budget: it prints the real device error name once and charges weights only, while a *measured* zero still refuses ([#122](https://github.com/yusiwen/minfer/issues/122)). CPU is unbounded unless `GraphAllocator::set_memory_budget` sets one.

The two readings of `Reported` are not interchangeable ([#1038](https://github.com/yusiwen/minfer/issues/1038)). Metal's `recommendedMaxWorkingSetSize` ([#53](https://github.com/yusiwen/minfer/issues/53)) is a **working-set cap**, so its default budget is three quarters of the cap and the registered weights are charged against it. CUDA's `cudaMemGetInfo` reports bytes **remaining** after the resident weights, persistent KV regions and pooled buffers, so its default budget is an envelope of `resident weights + 3/4 * (free + pooled)`. The weights are added back once, and `pooled` is added back because the pool has already reduced `free`. Persistent KV is never added back: it is already inside `free`'s deduction. This keeps `weights + pooled + request <= budget` as the one comparison, counts weights and KV once, and holds back a quarter of the pre-pool free bytes as the activation reserve.

`memory_report(backend)` is the accounting surface: `pool_bytes` (what the pool **holds** — it only grows when the pool creates a buffer, so a recycled class buffer is not charged twice; `Backend::pool_len` is the probe), `live_bytes`, `peak_live_bytes`, `weights_bytes`, `budget`, `headroom_bytes()`.

The class ladder lives in `graph/allocplan.rs` (`class_size`: powers of two to 16 KiB, then 16 KiB steps), and **the pools allocate at it**, so two shapes in one class share a buffer across a rebuild. Two rules follow; both are latent bugs that rounding turned real. (a) A node's **logical** length is `BufRef::len`: `fill_input` checks the data against it and writes through `Backend::write_host_window`, and every capture read is windowed (`scheduler::window_of`). `write_host` keeps the exact-length contract for the persistent KV regions and staging. (b) An input is host-filled **before** execution, so it must never take a buffer that this build's `sweep` released; all inputs are placed before the walk. A liveness extension (in-place alias, D1 view) must move the buffer's `buf_alive` deadline too (`extend_through_views` → `extend_buffer_alive`).

**S3 splits reservation from assignment**: a released classed buffer goes to a reservation table (`slots`, keyed by `(backend, class)`), and `alloc_class_in_pool` takes the smallest idle id of the class. That is deterministic; a LIFO list would move a rebuilt graph's slots around. A rebuild therefore **re-maps**: `alloc_buffer`/`free_buffer` are not called, CUDA's `pool_gen` does not move (so its captured graphs survive), and the same topology gets the same slots. `MemoryReport` carries the reservation's depth (`idle_slots`, `reserved_classes`), and `CpuBackend::alloc_count` is the CPU twin of `pool_gen` for the gate.

`GraphCache` holds one graph per `GraphParams` (MRU, `MAX_CACHED_GRAPHS`), so a switch is `try_reuse` → `alloc_graph` with **no** build and no fusion pass (`stats()` reports builds vs reuses). Cross-boundary staging is charged to `pool_bytes` but still allocated exact; backend-internal scratch is not in the report.

Metal's `weights_bytes` **charges what `MpsState` registered** ([#299](https://github.com/yusiwen/minfer/issues/299)): the mmap-backed `NoCopy` weight slices and the per-weight copies alike. So the E4 gate subtracts the resident weights exactly as the E5 `auto` fit already charges them from the GGUF index. The term was the trait default `0` until #299, and that default let the gate admit the weight bytes while the pool it protects had less room (on the measured Mac, a 7B Q4_K_M's ~4.4 GiB against a 38 339 MiB working set).

**Optional weight expansion planes (#1038).** The CUDA backend's optional planes (q6_K `dpl`/`exp`/`dsc`, q4_K `dsc`/`dpl`, q5_K `dsc`, q8_0 `p32`/`kmajor`/`pad48`) are caching or pre-expansion copies, not required weights: every consumer has a raw fallback. They must not consume the memory that the raw weights, persistent KV or activation pool need.

Direct registrations without a loader plan use the per-plane fallback `free > extra + extra/4 + free/4` (`allocplan::optional_plane_admitted`). A loader path sizes a per-load cap before the first registration: `CudaState::begin_optional_plane_plan(raw_device_bytes)` computes `free at load start - raw device weight bytes - free_at_load_start/4`. Here `raw_device_bytes` (`weight_reg::cuda_registered_weight_bytes`) counts every on-device tensor at its registered size, including q6_K's 224-byte padding and the fused QKV/FFN concat copies. Every optional plane is charged against that cap, so an early plane cannot make a later raw registration fail. The first skip per family prints the tensor, need, used/cap, raw bytes, reserve and current free, and the raw path serves that tensor.

The reserve denominator is **free**, not total. GB10's unified memory can show only ~43 GB free of 124 GB under page-cache pressure, and a quarter of total would reject planes the device can hold. With a quarter of free, all 7B planes fit on GB10 and 0.6B/7B Q4_K_M stay unchanged, while A2000/2080 Ti planes fit or are skipped with a recorded reason instead of exhausting VRAM. §1.1 tabulates the nine classes.

Admission is additionally **consumer- and type-aware** where a plane has only MatMul consumers. The three Q8_0 planes (`q80_p32`/`q80_pad48`/`q80_kmajor`), the Q5_K `W_dsc` plane and the Q4_K decode dense split-plane (whose consumer is the `nt == 1` MMVQ family) are not built for an embedding-only `token_embd.weight` or a non-matching weight type (#1031, #1116, #1151). The two Q8_0 **prefill** planes (`q80_pad48`/`q80_kmajor`) are also **device-gated** on the MMQ prefill path (`cuda.mmq_active()`). Turing/sm_75 and `MINFER_MMQ=0` run the f16 prefill GEMM, so those loads build neither plane and leave the cap to the decode `q80_p32` plane, which follows the type/consumer rule alone (#1117, record 229).

### 1.1 The nine optional weight planes

The list above is exhaustive: the nine `plane_budget_ok` tags in `src/cuda` are
the nine classes below. Every class is optional (the raw fallback serves any
consumer if a plane is absent or skipped), is charged against the per-load cap
above, and is a ledger entry freed with its weight. `id` is the GGUF `ne[0]`
(input width), `od` the `ne[1]` (output rows), `nb = id / 32`,
`nbe = ceil(id / 256)`, `dpl_row = (nbe * 210 + 15) & ~15` for q6_K, and
`dpl_row = (nbe * 144 + 31) & ~31` for q4_K; sizes are in bytes.

| class | layout / purpose | size (bytes) | consumer | default / gate | docs |
|---|---|---|---|---|---|
| `q6k_dpl` | Q6_K decode dense split-plane (`[ql/qh/sc/d]` per row, 16-B aligned; removes the 14-B dead pad of the 224-B row) | `od * dpl_row` | q6_K decode MMVQ (`q6_k_q8_mmvq*`) | on; `MINFER_Q6K_DPL` (`=0` off); `id % 256 == 0` | [record 76](./cuda_optimization_steps/76-d4-4-dpl-q6k-final.md), [GLOSSARY](./GLOSSARY.md) |
| `q4k_dpl` | Q4_K decode dense split-plane (`[qs: nbe*128 B][sc: nbe*16 B]` per row, 32-B-aligned stride; one 256-bit qs load + one `uint4` header load per 64-element pair) | `od * dpl_row` | q4_K decode MMVQ (`q4_k_q8_mmvq_v2_dpl` / `q4_k_q8_mmvq_r8_dpl`) | on the measured GB10 tier only (`device_tier::q4k_dpl_available`); `MINFER_Q4K_DPL` (`=0` off); `id % 256 == 0`; MatMul weights only (#1116) | [record 228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md), [ADR-0086](./adr/0086-the-q4k-decode-dense-split-plane-is-built-on-the-measured-gb10-tier-only.md) |
| `q6k_exp` | Q6_K prefill dense centered-int8 `W_exp` (1 B/element); B staging becomes a pure `cp.async` copy | `od * id` | q6_K prefill NB-BT B staging (`mmq_raw_nb_bt_q6k_kernel`) | on; `MINFER_MMQ_Q6K_NB` and `MINFER_MMQ_Q6K_EXP` (either `=0` off; `Q6K_EXP=0` also drops `q6k_dsc`); `id % 256 == 0` | [record 56](./cuda_optimization_steps/56-r53-q6k-wexp-cpasync-bundle.md) |
| `q6k_dsc` | Q6_K prefill f32 `d·sc` pair plane (2 f32 per 32 weights) | `(id / 32) * od * 8` | q6_K prefill NB-BT dsc staging (`mmq_raw_nb_bt_q6k_kernel`) | on; rides the `q6k_exp` gate; `id % 256 == 0`, `od % 2 == 0` | [record 59](./cuda_optimization_steps/59-r56-q6k-a-cpasync-wdsc.md) |
| `q4k_dsc` | Q4_K prefill f32-pair `W_dsc` plane (2 f32 per 32 weights) | `(id / 32) * od * 8` | q4_K prefill raw-NB BT (`mmq_raw_nb_bt_kernel` q4_K arm) | on; `MINFER_MMQ_Q4K_DSC` (`=0` off) + raw-NB/A-transpose on; `od % 2 == 0`, exact q4_K payload | [record 62](./cuda_optimization_steps/62-r59-q4k-wdsc-plane.md), [ADR-0035](./adr/0035-the-q4k-dsc-plane-admission-is-two-gates.md) |
| `q5k_dsc` | Q5_K prefill f32-pair `W_dsc` plane (2 f32 per 32 weights) | `(id / 32) * od * 8` | q5_K prefill raw-NB DSC=true arm | **off** (opt-in `MINFER_MMQ_Q5K_DSC=1`); Q5_K MatMul only, MMQ device, raw-NB/A-transpose; `id % 256 == 0`, `od % 2 == 0`, exact payload | [record 184](./cuda_optimization_steps/184-q5k-raw-decode.md), [ADR-0085](./adr/0085-the-q5k-dsc-plane-is-matmul-only-and-stays-opt-in.md) |
| `q80_p32` | Q8_0 decode split pair: 32-B payload + 2-B scale per 34-B block (two buffers, one class) | `od * nb * 34` | q8_0 decode MMVQ (`q8_0_p32_q8_mmvq*`) | on for a Q8_0 **MatMul** weight with `id >= 2048`; embedding-only `token_embd` gets none (#1116); `MINFER_NO_Q80_P32=1` off; **not** device-gated (the decode MMVQ arm runs on Turing and under `MINFER_MMQ=0`; #1117) | [record 104](./cuda_optimization_steps/104-q80-p32-split-plane.md), [record 125](./cuda_optimization_steps/125-q80-gemm-p32-plane.md), [record 206](./cuda_optimization_steps/206-q80-plane-consumer.md), [record 229](./cuda_optimization_steps/229-q80-prefill-plane-device-gate.md) |
| `q80_kmajor` | Q8_0 chunk-major permutation of the same 34-B blocks (chunk-contiguous B staging) | `od * nb * 34` | q8_0 prefill B staging (`mmq_stage_b` TYPE 0, when pad48 is absent) | effectively off: `q80_pad48` (on) wins; registers only for a Q8_0 MatMul weight with `MINFER_MMQ_Q80_PAD48=0` and `MINFER_MMQ_Q80_KMAJOR` not `=0` (`from_env` on; `EngineConfig::default` false); embedding-only `token_embd` gets none (#1116); **MMQ prefill only** (`cuda.mmq_active()`; Turing/sm_75 and `MINFER_MMQ=0` build none, #1117) | [record 126](./cuda_optimization_steps/126-q80-gemm-chunk-major.md), [record 206](./cuda_optimization_steps/206-q80-plane-consumer.md), [record 229](./cuda_optimization_steps/229-q80-prefill-plane-device-gate.md) |
| `q80_pad48` | Q8_0 48-B padded block: 32-B payload + f16 scale + 14-B zero pad | `od * nb * 48` | q8_0 panel prefill (`mmq_raw_wide_nt` q8_0 arm) | on for a Q8_0 **MatMul** weight; embedding-only `token_embd` gets none (#1116); `MINFER_MMQ_Q80_PAD48=0` off (falls back to `q80_kmajor` when allowed, else raw); **MMQ prefill only** (`cuda.mmq_active()`; Turing/sm_75 and `MINFER_MMQ=0` build none, #1117) | [record 148](./cuda_optimization_steps/148-pad48-plane-p0.md), [record 149](./cuda_optimization_steps/149-pad48-plane-p1.md), [record 152](./cuda_optimization_steps/152-q80-panel-default.md), [record 206](./cuda_optimization_steps/206-q80-plane-consumer.md), [record 229](./cuda_optimization_steps/229-q80-prefill-plane-device-gate.md) |

`q6k_dsc` is gated by `q6k_exp`/`q6k_nb`, not by
`MINFER_MMQ_Q4K_DSC`, which gates only `q4k_dsc`. `q80_kmajor` and
`q80_pad48` are alternatives (pad48 is preferred); `q80_p32` is registered
independently of that choice. All Q8_0 planes require `id % 32 == 0`, and all
three are **MatMul-only and Q8_0-only**. An embedding-only `token_embd.weight`
(a separate `output.weight` exists) gets none, while tied embeddings keep them
for the lm_head; a non-Q8_0 tensor gets none either (#1116). The two prefill
planes are also **device-gated** on `cuda.mmq_active()`. The MMQ prefill kernel
is their only consumer, so a Turing/sm_75 card (tier `mmq=false`) or a
`MINFER_MMQ=0` load builds neither (#1117; record 229). The decode `q80_p32`
plane is not device-gated — its MMVQ arm runs on those devices — so a non-MMQ
Q8_0 load keeps exactly the p32 planes it can read. This is the same
consumer-aware admission as the Q5_K `W_dsc` gates
(`q5k_dsc_plane_admitted`, ADR-0085). Registration, ledger ownership and the
gate family are described in [CUDA-BACKEND-DESIGN.md](./CUDA-BACKEND-DESIGN.md).

**Skip visibility (#1133).** A load that skips a plane is a different measurement,
not a silently smaller one. `minfer bench -o json` reports the load's plan and
admission tally as `optional_planes`, and `scripts/bench_matrix.py` records
`plane_skips` and can fail the run (`[run].require_zero_plane_skips` or
`--strict-planes`, overridden by `--allow-plane-skips`). A page-cache-limited load
has measured impact: the first README-refresh pass (14–19 GiB free of 124 GiB)
skipped four q6_K/q4_K planes on 14B Q4_K_M and two q80 planes on 7B Q8_0, reading
14B prefill 1,622 vs 2,034 tok/s and 7B Q8_0 3,973 vs 4,077 tok/s after eviction
(records [214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md) §5 and
[216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) §5). The
README-window protocol and the eviction recipe are in
[BENCHMARK-HARNESS.md](./BENCHMARK-HARNESS.md); the change record is
[record 224](./cuda_optimization_steps/224-optional-plane-skip-visibility.md).

## 2. Layer offload is one plan read in three places (E5)

14. **Layer offload is one plan read in three places (E5).** `graph/offload.rs` owns `OffloadPlan { gpu_layers, n_layers }`: blocks `0..gpu_layers` run on the device and the rest on the CPU, and tensors *outside* any block (embedding, final norm, `lm_head`) follow the device only when **every** block is offloaded (`device_holds_unblocked` — llama.cpp's `n_gpu_layers > n_layer` convention, stated once). The request is `--gpu-layers N` (CLI) or `MINFER_GPU_LAYERS=N` (environment; unset = every block a device can hold, the pre-E5 behaviour). `OffloadRequest::plan` resolves it **purely** (CI-tested), and a spelling that is not a block count is a refused load, never a guess.

The three readers must agree on the same number. (a) The **loader** registers a tensor on the device only when `OffloadPlan::allows_weight(name)` says so, taking the block from the registry name (`block_of`: `{ns}blk.{i}.…`, including the fused `blk.{i}.attn_qkv` / `blk.{i}.ffn_gu` concat copies). (b) The **builder** stamps `CNode.layer` (`GraphBuilder::set_layer`, once per block) and gates the device-only fused forms on `layer_gpu = gpu && il < gpu_layers`. (c) The **assignment pass** (`BackendScheduler::assign_backends` → `GraphAllocator::supports_for(op, dtype, layer)`) never offers the device for a block past the plan.

`CParams.gpu_layers` carries the plan into the reuse identity, because the assignment is topology. The load verifies the plan against what was registered and drops to CPU-only with a printed reason when the offloaded blocks' weights are not usable there; `offload_report` prints where the blocks landed with the measured device bytes.

**S2 (the automatic fit)** adds the `auto` spelling. The loader measures each block's weight bytes from the **GGUF index** (`GgufTensorInfo::nbytes`, before anything is loaded — the filter *is* the plan) and fits the largest **prefix** into the weight budget. `fit_blocks` is pure and takes a prefix, not a knapsack, because the plan is `0..gpu_layers` and a gap would put a CPU block between two device blocks for nothing. The fit holds back a quarter for the KV arenas and the activation pool. The budget is `MINFER_GPU_MEM=<MiB>` if set, else **three quarters of the device's own answer** (CUDA's free bytes; Metal's `recommendedMaxWorkingSetSize` since [#53](https://github.com/yusiwen/minfer/issues/53)) — the same default E4's feasibility gate uses, and the same resolver (`models::device_memory()`), so the fit and the gate talk about one number (`weight_budget`). Both device backends report a number on their platform. Only a device with no state at all (the CPU, or a singleton that could not be created) fits nothing without `MINFER_GPU_MEM`, and a **failed** device query refuses `auto` naming the real error instead of reading it as "0 bytes free" ([#122](https://github.com/yusiwen/minfer/issues/122)).

<figure class="book-figure">{{#include figures/48-offload-plan-readers.svg}}</figure>

*Figure 48.1 - one plan read three times: a prefix, never a gap, and the same number in the loader, the builder and the assignment pass.*

## Decisions governing this document

This page is the *current contract*; the decisions behind it are frozen in the ADR corpus:
- [ADR-0015](adr/0015-the-offload-auto-fit-takes-a-prefix.md) — The offload `auto` fit takes a prefix, not a knapsack
- [ADR-0016](adr/0016-a-failed-device-query-is-not-a-zero-budget.md) — A failed device-memory query is not a zero budget
