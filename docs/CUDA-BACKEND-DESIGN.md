# minfer CUDA Backend Design

How minfer runs the compute graph on an NVIDIA GPU: the `CudaBackend` graph executor, the `cuda.rs`
device layer, the kernel families it dispatches, the CUDA Graph capture/replay machine, and the
memory and safety rules that hold it together.

> **Status.** Landed. Phase 7 (7a–7e) shipped the backend, and the later campaigns (Phase 8, R/P5,
> the MMQ line, the decode campaign D1–D4, D5-R speculative decoding) built on it. Every mechanism
> described here is implemented in the tree.
> Baseline: `HEAD = 916a7d2` (2026-09-14).
>
> **Provenance.** This file was `docs/CUDA-BACKEND-PLAN.md`, written before Phase 7 as a plan. The
> section skeleton is preserved; the body has been rewritten in the present tense against the
> current code, and the plan-time "current state" / "placeholder" / v1-matrix text has been replaced
> by the landed design. Plan-era commit hashes that no longer resolve are noted where cited.
>
> **Related records.** This document is the backend *design* (what it is and how it fits the graph).
> The optimization campaign — every measured lever, accepted or reverted — lives in
> `docs/CUDA_OPTIMIZATION.md` (live state + §0 history table + Appendix A env-gate reference) and its
> expansion layer `docs/cuda_optimization_steps/` (one document per step). `docs/CUDA-TECH-PRIMER.md`
> explains the GPU techniques, `docs/GPU_SAFETY.md` holds the hard safety rules (CUDA section), and
> `docs/inference_e2e_walkthrough/15-cuda-backend.md` narrates the backend for a first-time reader.
> The graph contract this backend implements is `docs/COMPUTE-GRAPH-DESIGN.md` §3.5/§9.

---

## 1. Design Goals and Outcome

### 1.1 Goal

Implement `CudaBackend` (`src/graph/cuda_backend.rs`) as the third backend of the compute graph by
**wrapping** the existing `src/cuda.rs` device layer, not stubbing it. On a CUDA machine the whole
per-layer chain then runs on the GPU through the standard
`build → assign → fuse → alloc → execute` pipeline, with the same correctness contract as CPU and
Metal: backend placement is decided at build time, kernel-invariant violations return `Err`, and
there is never a silent mid-run fallback.

### 1.2 Outcome

| Goal | Landed outcome | Evidence |
|---|---|---|
| `CudaBackend` wraps `cuda.rs` in the `Backend` trait | `cuda_backend.rs` implements the full trait (pool, name→ptr weights, per-op dispatch, host transfers, graph replay); the device layer keeps the registry, streams and kernel launchers | §2, §4.1–§4.2 |
| Per-op dispatch, not a whole-layer call | Every `Op` the model builders emit has a CUDA arm; the legacy `cuda.rs::layer_gpu` is no longer driven | §4.4 |
| Per-node placement decided at build time | `supports_op` + the model-level `weights_on_cuda` all-or-nothing gate feed `CParams.gpu`; the scheduler splits the graph | §4.3, §4.6 |
| Weights resident from load, no execution-time host copies | The loaders register every graph-referenced tensor by name at model load; `execute_node` resolves pointers from the registry | §2.3, §4.6 |
| CUDA Graph capture/replay | Decode splits capture after a 2-run warmup and replay as one launch; repeated identical-nt prefills capture too (default on since R3-B); keyed by `(uid, node range)` with pool-generation invalidation | §4.8 |
| Same correctness gates as Metal | Per-op parity tests, per-quant matmul parity, capture bit-parity, greedy-text equality vs CPU; CPU-vs-GPU logits differ by design (f32 activations vs Q8_0) and are compared with tolerance classes | §7 |
| Performance | Current README (2026-12-27, pp2048/tg128, llama.cpp `ca3d5a3e1`): 7B Q4_K_M prefill 4,121 tok/s (1.193×) and decode 53.8 tok/s (1.112×); Qwen3-0.6B rows (prefill 1.239×/1.316×, decode 0.962×/0.844×) and 0.5B Q4_K_M (prefill 1.124×, decode 0.993×) are in the same table; affected decode rows are the #1107 gate arms and the #1111 Q5_0 path (q8-activation tolerance class); the historical campaign ledger is `CUDA_OPTIMIZATION.md` §1, current numbers are in record 214 | §5, README.md Performance, record 214 |

### 1.3 Non-goals

- **Multi-GPU / tensor split** (llama.cpp's split machinery) — single-GPU engine.
- **FP16/BF16 activations and cuBLAS/cublasLt.** Prefill uses f16 weight tiles and int8 tensor-core
  MMQ, and the key-value (KV) cache can be f16. Activations stay f32, and the matmul path is
  minfer's own.
- **IQ\*/Q2_K/Q3_K kernels** — not implemented and not planned without a model that needs them.
- **Windows** and a **self-hosted CUDA CI runner** (deferred; device-gated tests skip gracefully).
- **`graph_optimize`-style node reordering** — the graph topology is the builder's decision.

### 1.4 Related records

| Topic | Where |
|---|---|
| Optimization history, current state, env-gate reference | `docs/CUDA_OPTIMIZATION.md` |
| Per-step records (every lever, accepted/reverted/closed) | `docs/cuda_optimization_steps/` |
| GPU technique primer | `docs/CUDA-TECH-PRIMER.md` |
| Safety rules (capture windows, D2H staging, weight ownership) | `docs/GPU_SAFETY.md` (CUDA section) |
| Graph contract (IR, allocator, scheduler, backend trait) | `docs/COMPUTE-GRAPH-DESIGN.md` |
| Beginner narrative of this backend | `docs/inference_e2e_walkthrough/15-cuda-backend.md` |
| MMQ analysis, speculative decoding | `docs/LLAMA-CPP-MMQ-ANALYSIS.md`, `docs/SPECULATIVE-DECODING-PLAN.md` |

---

## 2. Architecture at a Glance

### 2.1 Three layers

| Layer | File | Role |
|---|---|---|
| Graph executor | `src/graph/cuda_backend.rs` | Implements `Backend`: device buffer pool, per-op dispatch, positions conversion, CUDA Graph state machine, trace staging, error contract |
| Device layer | `src/cuda.rs` | `CudaState` context: device probe, weight registry, the per-instance stream binding (`bind_stream`/`stream`/`create_stream`), `extern "C"` kernel launchers, CUDA Graph API, pinned/staging memory, per-stream activation scratches, MMQ caches and gate reads |
| Device tier table | `src/device_tier.rs` | cc-keyed tier rows (measured GB10 + llama.cpp-adopted consumer rows + GENERIC) resolved once at init; feeds the MMQ gate, smem feasibility and plane-VRAM budget checks. Design + status: `DEVICE-ADAPTATION-PLAN.md`, docs 105–106 |
| Kernels | `src/cuda/kernels/*.cu` + `common.cuh` | The `__global__` kernels (quantized matmul families, attention, norms, elementwise, KV store, embedding gather, quantize planes) — 17 nvcc translation units since [#263](https://github.com/yusiwen/minfer/issues/263) |
| Build chain | `build.rs` | Opt-in `--features cuda`, nvcc/`-ccbin` probe, per-arch SASS/PTX (incl. native sm_121), cudart link + rpath |

The split is deliberate: `cuda.rs` is the only place that touches the CUDA runtime API, and
`cuda_backend.rs` is the only place that knows about graph nodes.

### 2.2 The `CudaBackend` surface

```rust
pub struct CudaBackend {
    state: &'static crate::cuda::CudaState,   // process-wide device context
    stream: *mut c_void,                      // THIS instance's non-blocking stream (#188)
    kv_layout: i32,                           // KV layout tag for this instance
    pool: Vec<CudaBuf>,                       // id -> { ptr, bytes }
    free: Vec<usize>,                         // byte-length-matched free list
    pool_gen: u64,                            // bumped on every pool allocation
    pos_scratch: HashMap<usize, (*mut c_void, usize)>, // one i32 plane per source input
    pos_memo: HashMap<usize, (u64, u64)>,     // per-input memo: (exec_gen, pool_gen)
    exec_gen: u64,                            // execution-window generation for pos_memo
    graph_execs: Vec<CapturedGraph>,          // instantiated graphs
    graph_runs: HashMap<(u64, (usize, usize)), u32>, // warmup counters
    capturing: Option<(u64, (usize, usize))>, // open capture window (on `stream`)
    graphs_mode: GraphMode,                   // Enabled / Disabled
    prefill_capture: bool,                    // default ON (MINFER_NO_PREFILL_CAPTURE opts out)
    cap: crate::cuda::CaptureStaging,         // viz/trace async D2H staging
}
```

`new()` returns `None` when `CudaState::get()` fails, which is how `GraphAllocator::enable_cuda`
declines. The device layer handles both failure causes: no device, or `MINFER_DISABLE_CUDA=1`. The
struct is `unsafe impl Send/Sync`: raw device pointers are dereferenced only by the GPU, and
mutation happens only through `&mut self` (mirroring `MetalBackend`).

### 2.3 Weight residency and registry

Every graph-referenced tensor is uploaded once at model load and referenced by name afterwards:

- `CudaState::register_weight(name, data)` allocates a device buffer and makes a host-to-device
  (H2D) copy into it; the same name, size **and** model fingerprint reuse the same device copy
  (reloading the same GGUF must not leak a second device model), while a different fingerprint or
  size replaces the entry with a fresh device copy. The replaced buffer is **not** leaked: it stays
  in the ownership ledger under its own model registration. It is freed when that registration is
  released, or retained until the last captured graph referencing it is dropped. The whole lifetime
  contract and the ledger are below.
- `has_weight_of_size(name, raw_len)` is the size-aware gate used by the model wiring. It matches
  repacked weights by their **original** raw length, so a foreign-architecture entry reads as "not
  registered" and that model stays on CPU.
- `get_weight_ptr(name)` is the only lookup the executor uses.
- Quant-specific registrations: Q6_K uses a 224-byte-padded repack
  (`register_weight_q6k_padded`, enabling 16-byte `uint4` loads). Q8_0 optionally registers a p32
  split plane (`register_weight_q80_p32`, the decode plane, built on every tier) and, only where
  the MMQ prefill path is active (`cuda.mmq_active()`, #1117), the `q80_pad48` / `q80_kmajor`
  prefill planes. Q6_K/Q4_K optionally build pre-expanded / pre-decoded
  planes (`register_weight_q6k_exp`, `register_weight_q6k_dsc`, `register_weight_q4k_dsc`, and the
  D4-4 `{name}__dpl` / #1151 `{name}__q4dpl` dense split planes; the Q4_K one is built only on
  the measured GB10 tier, `device_tier::q4k_dpl_available`). Plane maps are keyed by the
  weight's device pointer and looked up inside the consumer (`prefill_mmq` for the prefill planes,
  the decode MMVQ wrappers for the dpl planes). The complete set of nine optional-plane classes is
  tabulated in [MEMORY-POLICY-DESIGN.md §1.1](./MEMORY-POLICY-DESIGN.md); each class has its size
  formula, consumer, default gate and per-class record link.
- **The q4_K `W_dsc` plane is admitted for q4_K and only q4_K** (`src/q4k_dsc.rs`,
  `q4k_dsc_plane_admitted` — issue [#165](https://github.com/yusiwen/minfer/issues/165)). The rule
  has two halves: the *type* gate (`TensorType::Q4_K` is the one type `mmq_raw_nb_bt` dispatches the
  dsc template for, so the loader admits no other type) and the *payload* gate (`raw.len()` must be
  exactly `od * (id / 256) * 144`, q4_K's own block layout — **equality, not a lower bound**).
  `register_weight_q4k_dsc` re-checks the payload before the budget query and before
  `expand_q4k_dsc`, and `expand_q4k_dsc` itself returns `None` for a payload it cannot index, so a
  direct caller cannot bypass either. Why both: a q4_0 payload has exactly q4_K's bytes/element
  ratio (18/32 == 144/256), so the size check cannot refuse it; a q8_0 payload (34/32) is *longer*
  and would be misread as 144-byte q4_K super-blocks; and a future type with a *smaller* ratio (a
  2-bit K-quant: 84/256) is *shorter* than the row arithmetic needs, so the size check is what
  refuses it instead of reading past the tensor. The check cannot tell a q4_K payload from another
  type's bytes of the same length — that is the type gate's job.
- **The per-tensor registration dispatch is one shared rule** (`src/models/weight_reg.rs`,
  issue [#167](https://github.com/yusiwen/minfer/issues/167)). Both loaders call
  `register_cuda_weight` for every tensor the E5 plan puts on the device. It carries the whole
  contract: the quantized-type `matches!` set, the F16 raw branch, the F32 (1-D norms/biases vs
  2-D matmul weights) branch, the Q6_K padded repack, the q8_0 p32 plane, the q4_K `W_dsc` plane
  under `q4k_dsc_plane_admitted`, and the `clear_mmq_nb_bt_only` rule. The **decision**
  (`cuda_weight_reg`) is pure: no `CudaState`, no environment, with the r59 dispatch gates passed
  in. CI's CPU job therefore *runs* its tests, exactly like `src/q4k_dsc.rs`. Both loaders
  previously carried a copy of this block, and the copies had drifted twice: the qwen3 copy had
  neither the f16 branch (#141) nor the q4_K dsc call (r59/#165), so an f16 Qwen3 fell to the CPU
  and a q4_K Qwen3 kept the in-kernel scalar dsc decode. The graph-side type gate is per
  architecture and must list the same types (`Qwen3Graph::weights_on_cuda` gained F16 in #167).
- A per-weight f16 dequant cache (`w16_cache`) is enabled by the loader only when quantized matmul
  weights exceed 2 GiB **and** MMQ is off; `MINFER_NO_W16CACHE=1` reverts.
- `ModelLoadGuard` (reentrant, process-wide) serializes loader registration so two models with
  same-named tensors cannot interleave, and real-model tests hold it across their forwards.

#### Weight lifetime and the ownership ledger (#758, ADR-0078)

The name map (`weights`) is a **lookup**, not an ownership record. Ownership is
`model_allocs: HashMap<usize, DeviceAlloc>` — every model-scoped device allocation
with its pointer, size, owner registration ids and a `retired` flag. The loader
calls `begin_model(fingerprint) -> Arc<CudaModelRegistration>` before the first
weight registration and stores the handle on the model (`Qwen2Model::cuda` /
`Qwen3Model::cuda`). The registration id is separate from the fingerprint, so two
loads of one file share the fingerprint (and reuse the device copy) yet remain
separately releasable.

The contract, in the four states an allocation can be in:

1. **Owned** — one or more live registrations list it. The name map serves the
   current buffer; `get_weight_ptr` is unchanged.
2. **Replaced** — a different fingerprint registered the same name. A new
   allocation becomes the name's current buffer; the old allocation keeps its
   owner and stays charged.
3. **Released** — the model's `Arc<CudaModelRegistration>` dropped. The id leaves
   every owner list; an allocation with no owners left is freed immediately
   (`cudaFree` after the context stream is synchronized), its current names and
   companion-plane entries removed. `ReleaseOutcome::Freed { bytes }` records it.
4. **Retired** — the same release, but at least one captured graph is live. The
   buffer is kept, and `ReleaseOutcome::Retained { bytes, captures }` names why. The
   names are removed (a dropped model must not be served), and the bytes stay
   charged. `CapturedGraph` owns a `CaptureLease`, and the last lease's drop frees
   every retired allocation and records `Freed { bytes }`. Every path that clears or
   replaces captured execs (`CudaBackend::drop`, `set_kv_layout`, the graph-mode
   toggles, a `pool_gen`/layout/regime mismatch) drops leases naturally.

`weights_bytes()` sums **the ledger** (retired allocations included), not the name
map, so E4's weights term and `cudaMemGetInfo` describe the same memory. The
companion planes (q6_K exp/dsc/dpl, q4_K dsc/dpl, q5_K dsc, q8_0 p32/kmajor/pad48; see the
nine-class table in [MEMORY-POLICY-DESIGN.md §1.1](./MEMORY-POLICY-DESIGN.md)) and
the lazily-built f16 prefill cache are ledger entries too: they are freed with the
weight, not left for the process lifetime. `forget_released` drops a
companion-plane map entry when either its key or its plane allocation is released,
so the q8_0 optional-plane maps (`q80_p32` pair, `q80_pad48` and `q80_kmajor` with
their stored `(od, id)` shape) cannot serve a freed plane after a reload that skips
the second registration (#1118); `q80_kmajor_plane` refuses a mismatched shape like
`q80_pad48_plane`. The two #758 device gates are
`a_cuda_reload_frees_the_first_models_device_weights` (free bytes return to the
pre-reload baseline within 128 MiB, outputs differ) and
`a_cuda_release_is_retained_while_a_capture_is_live` (the named `Retained` outcome,
then the deferred reap). The `#1118` map-lifecycle gates are
`cuda::q80_plane_lifecycle_tests`.

The graph-side CPU registry is separate: `register_graph_weights` registers into the allocator's CPU
backend, which is what a CPU split of a mixed graph executes from. The CUDA registry is filled by the
loaders at model-load time.

### 2.4 Streams, capture windows and the per-instance discipline

Everything the device path issues — kernels, `cudaMemcpyAsync` staging, events,
capture/replay, `synchronize` — runs on a **stream owned by the `CudaBackend`
instance**, not on a process-wide one. That is the #188 change:

- `CudaState` stays the process-wide **context**: the device, the name-keyed weight
  registry, the derived weight planes (`q6k_exp`/`q6k_dsc`/`q6k_dpl`/`q4k_dsc`/`q4k_dpl`/`w16_cache`) and
  the `device_memory`/`host_alloc` queries are genuinely context-scoped and shared.
- `CudaState::create_stream()` returns a fresh `cudaStreamNonBlocking` stream.
  `CudaBackend::with_layout` creates one per instance (no stream, no backend) and
  `Drop` destroys it after the pool, the scratches and the captured graphs.
- Every `CudaBackend` device operation starts with `let _bound = self.bind()`.
  `bind_stream` publishes the instance's stream in a thread-local;
  `CudaState::stream()` answers with it, so the ~60 launch/copy/event helpers in
  `cuda.rs` keep their signatures and still follow the instance. The stream
  consumers, named:

  | Consumer | How it gets its stream |
  |---|---|
  | kernel launchers (`cuda.rs`, the MMQ/attention/fused families) | `self.stream()` → the bound instance stream |
  | H2D input fill (`write_input_async`), D2D (`copy_device_to_device`), D2H staging (`copy_to_host_async`) | `self.stream()`; the pinned staging ring is keyed on the stream too |
  | events (`record_event`, `stream_wait_event`) and the F5 `copy_cross`/`await_cross` hooks | `self.stream()` via `enqueue_cross_host`/`take_cross`, both of which bind |
  | `cudaGraphLaunch` in `graph_replay_step`, `graph_begin_capture`, `graph_end_capture_to_exec` | `self.stream()` while the backend's own window is open |
  | `synchronize` / `state_sync` | `self.stream()` — one stream sync, counted per backend |
  | `copy_cells` (`kv_move_rows`) and `alloc_buffer`/`free_buffer` | the bound stream (the `cudaFree`/`cudaMalloc` themselves are context-wide) |
  | `Drop for CudaBackend` | binds, then frees pool/scratch/host/graph, then destroys its stream |
  | **weight registration** (`CudaState::register_weight`) | the **context** stream, never a backend's: an H2D copy queued on the context stream + `cudaStreamSynchronize(context)`, so it is stream-ordered and cannot be recorded into anybody's capture window |
  | **context-wide, stays shared** | `cudaMalloc`/`cudaFree`, `cudaMemGetInfo` (`device_memory`), `cudaHostAlloc`/`cudaFreeHost` (`host_alloc`/`host_free`), the weight registry and the derived planes, `cudaGetLastError` |

- **Activation scratch is per stream.** The `buf_hidden`/`buf_q8_prefill`/`buf_qa8_t`/
  `buf_q8_decode`/`buf_attn_partial`/… slots are now `StreamScratch`, a map keyed on
  the current stream, and the `MmqCache` memo is keyed the same way (a hit records a
  scratch pointer, so a shared memo would hand one engine's plane to another). The
  staging ring (`write_input_async`) is keyed on the stream for the same reason.
  Everything unbound (the legacy layer path, direct `CudaState` tests) keys on the
  context stream. That is why the #185 guard is **narrowed** to that path (§2.5).

**Device selection is bound per host thread.** `try_new` resolves one CUDA ordinal
(auto-select = highest compute capability, or `--gpu N`) and stores it on
`CudaState`. CUDA's current device is a per-host-thread variable and a new thread
starts at device 0, so the selected ordinal is rebound on demand through a
thread-local cache: `bind_stream` (every `CudaBackend` operation starts with it),
`CudaState::stream()`/`context_stream()`, `create_stream`, and every direct runtime
entry point (`cuda_malloc`/`cuda_free`, `get_or_grow`, copies, events,
`cudaMemGetInfo` queries, `graph_destroy`, pre-warm). On a single-GPU host this is a
no-op after the one `cudaSetDevice(0)`. On a multi-GPU host where the selected
ordinal is not 0 (e.g. nuc11: CUDA ordinal 0 = RTX 2080 Ti, ordinal 1 = RTX A2000),
the rebinding is the difference between worker threads driving the selected device and
workers that issue device-1 streams/pointers while their current device is 0 (#1125/#1126,
record 210). `minfer_optin_limit()` stays a process-wide static; that is safe
because every thread binds the same selected device before querying it.

**Capture mode.** Windows are opened with `cudaStreamCaptureModeThreadLocal`
(`graph_begin_capture`), not `cudaStreamCaptureModeGlobal`. Under Global another
thread's capture-unsafe driver call belongs to the window: it either invalidates the
capture (`cudaErrorStreamCaptureInvalidated`, 901) or faults inside the driver. The
recorded SIGSEGV ([#185](https://github.com/yusiwen/minfer/issues/185)) was exactly
that — one thread at `cuMemcpyHtoD_v2` under `register_weight` while another was at
`cuGraphInstantiateWithFlags` under `graph_end_capture_to_exec`. Thread-local mode
scopes invalidation to the capturing thread, so a registration on another thread is
benign. `MINFER_CUDA_CAPTURE_MODE=0|1|2` overrides the mode (relaxed / global /
thread-local) — it exists for the #188 probe's measurement, not for production.

**The #188 probe is the instrument.** `graph::cuda_backend::tests::
capture_window_on_one_thread_survives_a_weight_registration_on_another` opens a
capture window on one thread and issues a weight-registration copy on another while
the window is open. It then closes the window and checks both that `cudaStreamEndCapture`
returned `0` (never 901) and that the replayed graph produced the bytes it recorded.
It has two env knobs so the *mode* can be judged rather than assumed.
`MINFER_PROBE_STREAM=context` captures on the context (blocking) stream, the pre-#188
shared-stream model. `MINFER_PROBE_LEGACY_MEMCPY=1` issues the registration with
the pre-#188 blocking `cudaMemcpy`. Measured on GB10 sm_121, 5 process runs per cell
(90 s watchdog; `crash` = the probe's own assertion failed), 2026-09-27:

| capture stream | registration | mode | result |
|---|---|---|---|
| context (blocking), shared | blocking `cudaMemcpy` (pre-#188) | global (1, pre-#188) | **5/5 hang** |
| context (blocking), shared | blocking `cudaMemcpy` | thread-local (2) | **5/5 hang** |
| context (blocking), shared | blocking `cudaMemcpy` | relaxed (0) | **5/5 hang** |
| instance (non-blocking) | stream-ordered (this PR) | global (1) | 5/5 pass |
| instance (non-blocking) | stream-ordered | **thread-local (2, adopted)** | **5/5 pass** |
| instance (non-blocking) | stream-ordered | relaxed (0) | **5/5 `end_code=901`** |

Three measured readings, none assumed:

1. **The blocking copy is a hard deadlock, independent of the mode.** A blocking
   `cudaMemcpy` is issued on the legacy null stream, which implicitly synchronizes with
   every **blocking** stream — including the one holding the open capture window, which
   by construction cannot complete until the host closes it. All three modes hang 5/5.
   So the mode is *not* the fix for the historical setup; a stream-ordered copy on a
   non-blocking instance stream is.
2. **Relaxed is ruled out by direct measurement.** With the structural fix in place,
   `relaxed` still returns `cudaErrorStreamCaptureInvalidated` (901) — the exact code
   the acceptance forbids — in 5/5 runs (`cudaMalloc` inside the window also fails,
   `CUDA: failed to allocate 16384 bytes`). It is not adopted.
3. **Thread-local is the mode.** With it, the probe passes 5/5 in both the pre-#188
   shared-stream cell (the deadlock aside) and the instance cell. `global` also passes
   the instance cell, but it is the mode that lets a *foreign* thread's driver call
   belong to the capture, the class this ticket exists to remove.

Two readings. The **mode** is what makes the historical shared-stream setup safe
(global is not viable; thread-local and relaxed both are, and thread-local keeps the
capturing thread's own mistakes fatal, so it is the one adopted). The
**structural** change makes the mode irrelevant by removing the sharing. The
concurrent device gate
(`models::qwen2::graph::tests::cuda_kv::two_cuda_engines_forward_concurrently_and_stay_bitwise_identical`)
is the positive half: two engines on two threads, two distinct streams, bitwise equal
to their serial references.

**The prefill General Matrix-Multiply (GEMM) smem opt-in (#145, #147; lazy and gated since #218).**
A `gemm_f16_nt_kernel_t` instantiation whose dynamic shared memory exceeds the 48 KiB default must be
opted in with `cudaFuncSetAttribute(.., cudaFuncAttributeMaxDynamicSharedMemorySize, N)`: a launch
over an un-opted-in dynamic smem is rejected with `cudaErrorInvalidValue` and cannot succeed. The
number requested is the kernel's own byte layout — `As 2*TN*KS halves + Am 2*TN*KS floats (AF32 only)
+ Bs 2*TM*KS halves + Cs NW*256 floats`, TN = 64, NW = `blockDim.x/32` = 8. The function
`gemm_dynamic_smem_bytes(tm, ks, af32)` is the single source the launcher (`launch_gemm_f16`) reads;
before #145 an eager sweep carried a stale copy of it while the launcher carried a copy that dropped
the AF32 mirror. A request that exceeds the device's own
`cudaDevAttrMaxSharedMemoryPerBlockOptin` is **skipped with the reason printed** rather than called:
the call could only return `cudaErrorInvalidValue` (which `compute-sanitizer` counts), and the
instantiation cannot launch on that device at all. On GB10/sm_121 (limit 101376 B) that is exactly one
combination, `gemm_f16_nt_kernel_t<256,64,true>` at 122880 B.

**The design is eager pre-warm at context creation + lazy per-launch opt-in (#223 restored the eager
half).** [#188](https://github.com/yusiwen/minfer/issues/188)
deleted `gemm_prefill_smem_init`'s `CudaState::try_new` call site with no mention in its commit message
or its docs commit. Two later "dead code hygiene" commits annotated the orphan
`#[cfg_attr(not(test), allow(dead_code))]` instead of asking why a production-looking init had no
production caller. [#218](https://github.com/yusiwen/minfer/issues/218) removed the function and its
`checked`/`skipped` introspection, leaving the invariant tested but not **enforced** by production.
[#223](https://github.com/yusiwen/minfer/issues/223) put the runtime guarantee back **at the same
site**: `CudaState::try_new` calls the production entry `gemm_prefill_smem_prewarm_one(tm, ks, af32)`
once per process for every launchable combination (the `MINFER_GEMM_OPTIN_SET` X-macro in
`src/cuda/kernels/common.cuh`, shared with the fatbin lookup and the test seam). The placement *is* the argument:
`try_new` runs under `CUDA.get_or_init`, before the state is published, before any `CudaBackend`
exists, and therefore before the per-instance stream `graph_begin_capture` needs. So "the attribute
is set outside any capture window" holds **by construction**, not by inference from the warmup count
or the capture mode. It is once per process, not once per backend. The entry drives the **same**
`gemm_smem_optin<TM,KS,AF32>` the launcher reads, so the pre-warm and the lazy path share one
per-instantiation cache and one `cudaFuncSetAttribute` site; a cache-keying regression therefore
cannot hide behind the pre-warm (it would leave the pre-warmed instantiations un-opted-in, which the
gates read back from the device). A successful pre-warm prints nothing. A failure or a deliberate
over-limit skip is named per instantiation, and `MINFER_NO_GEMM_PREWARM=1` is the documented control
that skips the loop (same-binary A/B and the "lazy path alone" gate arms).

The **lazy per-launch opt-in stays** as defence in depth: `gemm_smem_optin` (called from the
launcher's `GEMM_ONE`) invokes the shared `minfer_smem_optin` helper on an instantiation's **first**
launch and caches the answer in a function-local `static` per instantiation (a test
injection is never cached). The helper names the site, the instantiation, the attribute, the requested
bytes, the queried device limit and `cudaGetErrorName`, clears the latch, and the launcher **does not
launch** when the answer is false. Its own `<<<>>>` error is read too (`minfer_launch_ok`) and returned
as 0, which `prefill_gemm_f16_inner` turns into an `Err`. The af32 wrapper `launch_gemm_f32a` returns
the same result. A request above `cudaDevAttrMaxSharedMemoryPerBlockOptin` is **skipped without calling
the attribute** on both paths, with the reason named. The same treatment covers every MMQ launcher
(`launch_mmq_nt`/`launch_mmq_raw_nt`/`launch_mmq_raw_nb_nt`/`launch_mmq_raw_nb_bt_nt`/
`launch_mmq_raw_nb_bt_q6k_nt`/`launch_mmq_raw_wide_nt`). The terminal two return 0 → `Err` at the
Rust caller; the fallback ones keep their documented `0 = clean fallback` contract. The operator's
signal stays the **first-launch site report**: a refused or skipped instantiation prints once, at the
launch site (`minfer_smem_optin`). The removed `checked`/`skipped` counters did not come back, and a
fully admitted pre-warm is silent.

**Why the invariant holds — the pre-warm by construction, then three defence-in-depth mechanisms.**
The historical claim was
that `cudaFuncSetAttribute` is illegal inside a capture window and poisons the context (error 700).
Nothing in the repository establishes whether that holds for the *adopted* mode (see the honest limit
below), so the design does not rely on the call being legal in a window; it relies on the call **never
happening in one**. The eager pre-warm makes that true by construction (above). The three emergent
mechanisms remain, now as the lazy path's fallback — called out at their sites (`graph_replay_step` in
`src/graph/cuda_backend.rs`, `gemm_smem_optin` in `src/cuda/kernels/gemm_wmma.cu`); any change to one is a
design change, not a tuning knob:

1. **The 3-run capture warmup** (`capture_warmup`, default 3): capture opens only from the third run
   of a `(uid, range)` key, and prefill-shaped graphs (`nt > 1`) capture by default since R3-B. An
   instantiation's first launch — the one that calls `cudaFuncSetAttribute` — therefore always runs
   uncaptured.
2. **`cudaStreamCaptureModeThreadLocal`** (#188's measured choice): the window belongs to the
   capturing thread, so a foreign thread's driver call cannot join it or invalidate it. Changing the
   mode must not silently change (1)'s guarantee.
3. **The per-instantiation cache**: the in-window launch re-reads the cached answer instead of asking
   the driver again, so the >48 KiB launch inside the window never calls the attribute. The cache is
   instantiated on the **`(tm, ks, af32)` template parameters**, not on a deduced `K`: every
   `gemm_f16_nt_kernel_t` shares one signature, and the pre-#218 `template <typename K>` gave the
   whole family one `static` (the #218 coverage gate found `<64,64,true>` answering for
   `<128,64,false>`, whose attribute had never been set). #223's pre-warm drives this same function,
   so the cache is exercised for every instantiation at context creation — the regression can no
   longer hide behind a sweep that bypassed the cache.

**The #218 gates pin that as observed behaviour.** `cuda_prefill_smem_optin_is_done_by_production`
(a real prefill forward in a fresh process; asserts the device's own `opted_in` read-back),
`cuda_prefill_smem_optin_refusal_fails_the_prefill` (the control arm:
`MINFER_TEST_CALL_FAIL=attr:gemm_f16_f16` makes the production prefill refuse the launch and name the
site), `cuda_prefill_smem_optin_is_never_set_inside_a_capture_window` (a >48 KiB prefill captures,
replays bitwise, and `gemm_smem_optin_in_capture_count() == 0`), and
`cuda_prefill_smem_lazy_optin_admits_every_launchable_instantiation` (every launchable >48 KiB
instantiation reads back opted in through the production function). The `capture_warmup` test seam
(`MINFER_TEST_CAPTURE_WARMUP=1`) is the mutation lever for the counter.

**#223 adds the runtime guarantee's own gate.**
`issue223_tests::cuda_prefill_smem_prewarm_opts_in_every_launchable_instantiation_before_any_launch`
runs in a **fresh process** and asserts, immediately after `CudaState::init()` and before any kernel
launch, that every launchable >48 KiB instantiation already reads back opted in; a second fresh
process with `MINFER_NO_GEMM_PREWARM=1` asserts the negation, so the read-back is not always `1`. It is
the detector for the mutation the #218 gates cannot see — a pre-warm that skips one `(tm, ks, af32)`
(the lazy path simply opts it in on first launch, so the coverage/counter arms stay green). The four
#218 arms run their fresh-process children with `MINFER_NO_GEMM_PREWARM=1`, the documented control, so
their claims stay the lazy path's and the pre-warm cannot make them vacuous.

**Cost.** The pre-warm loop's own duration is the fatbin's **one-time module load** — which the process
pays before the first kernel from it can run either way — so with `MINFER_OP_TIMING=1` the line reads
~2.3 ms warm, and the pre-split/synthetic 152.9 µs proxy was not the cost. The full measurement is in
[`docs/SOURCE-LAYOUT-PLAN.md`](SOURCE-LAYOUT-PLAN.md) §5.1:  the pre-split and post-split per-module
transcripts (warm and *page-cache-cold* — the correction that the ~6× cold factor is page-cache, not the
GPU clock), the 17-module split's effect on it, and the `MINFER_OP_TIMING` reading that only looks
smaller because it now times one seventeenth of the work. The Step 5 record in
[`docs/ARCHITECTURE-EXECUTION-PLAN.md`](ARCHITECTURE-EXECUTION-PLAN.md) holds the ticket-level entry.

The **net** effect is still the proxy's conclusion: the module load **moves** rather than appears,
but only because something later would pay it anyway. `prewarm_prefill()` (the r59 rider's
`minfer_prewarm_kernels`, called at the end of Qwen2/Qwen3 weight registration, before the first
forward) already pushes that fatbin load into the startup path. With the pre-warm on it costs
~2.3 ms; with the pre-warm off, ~4.5 ms — the same ~2.2 ms, moved earlier. **The coupling is
explicit and load-bearing: the ≈ 0 net holds only while a later step pays that same module load —
today `prewarm_prefill()`, otherwise the first launch from the fatbin. Move that rider after the first
launch, or remove it, and the pre-warm's loop becomes ~2.2 ms of net-new startup cost of the same
clock-dependent magnitude.** Controlled probe on the real binary (fresh process, `MINFER_MMQ=0/1` ×
`MINFER_GEMM_K64=0/1`): the first prefill forward is 2288–2314 µs with the pre-warm off and 78–120 µs
with it on; `prewarm_prefill()` is 4.3–4.6 ms off vs 2.2–2.4 ms on. The hot path is untouched:
`minfer bench -p 2048 -n 128`, same binary, 7 interleaved matched rounds, medians: `pp2048` 2546.55
vs 2544.34 t/s (**+0.09%**), `tg128` 236.30 vs 236.45 t/s (**−0.06%**), bar ±1%. The full transcript
is in the #223 record.

**The same-thread `ThreadLocal` in-window case: measured (2026-09-29).** This section used to carry
one open question: is `cudaFuncSetAttribute` legal inside a **same-thread**
`cudaStreamCaptureModeThreadLocal` window? It is now measured. The
`MINFER_TEST_CAPTURE_WARMUP=1` mutation arm drives the opt-in into the first, captured run, and on
GB10 sm_121 / CUDA 13.0 / driver 580.178.04 the call is **tolerated**: the attribute publishes, the
>48 KiB graph still captures, instantiates and replays bitwise-identically, and only
`gemm_smem_optin_in_capture_count()` moves. (The 2026-09-25 probe below measured the *Global* mode
instead; this one is the adopted mode.) The design nevertheless keeps the call out of the window:
that behaviour is not contractual across toolkits, and the counter gate is what makes "never set
inside a window" an observed property rather than a driver assumption. The full transcript is in the
#218 record.

**Measured correction (2026-09-25, CUDA 13.0 / driver 580.178.04 / sm_121).** A probe
(`/tmp/fix147_attr_capture_probe.cu`) shows the historical claim above no longer holds verbatim on
this runtime: `cudaFuncSetAttribute` returns `cudaSuccess` when called *inside* an open
`cudaStreamCaptureModeGlobal` window, both for the already-set value and for a new one. The eager
sweep that was in tree then has since been removed by #218 (it was already dead code: #188 had
dropped its caller). Because the launcher caches one answer per instantiation, it does not re-ask
inside a window either.
> **#223 forward note (2026-09-29):** the eager half is back, as a **pre-warm through the lazy
> entry**, not as the old sweep: `CudaState::try_new` calls `gemm_prefill_smem_prewarm_one` for every
> launchable instantiation, i.e. the same `gemm_smem_optin` cache the launcher reads. Nothing in the
> measured driver behaviour above changes; the point of the placement is to stop depending on it (the
> attribute is set before any window can exist, by construction). On the real binary the loop's
> measured cost is ~2.2 ms (the fatbin's one-time module load), which `prewarm_prefill()` already paid
> during registration — net new startup cost ≈ 0, hot path unchanged. See §2.4 and the #223 record in
> `ARCHITECTURE-EXECUTION-PLAN.md`.

### 2.5 Legacy surface

The pre-graph imperative path still compiles but is not driven by inference: `layer_gpu`,
`output_norm_gpu`, `init_kv_cache` + the `kv_k/kv_v/kv_size` slots, the `buf_*` persistent-slot pool
with `get_or_grow`/`upload_*`, the host-staged `quant_matmul_*` wrappers, and the old single-slot
capture API. Each carries a scoped `#[allow(dead_code)]` with a reason; the release build is
warning-free. The graph path owns KV through the allocator's persistent regions, so `init_kv_cache`
is bypassed entirely.

---

## 3. llama.cpp Reference Map

llama.cpp's CUDA backend (`ca3d5a3e1` at the time of the port) was the reference for the device
layer, the replay state machine and the kernel strategy. What was borrowed and what was deliberately
not:

| llama.cpp concept | minfer analog | Status |
|---|---|---|
| Backend interface (`graph_compute`, `synchronize`, async tensor set/get, `supports_op`) | `Backend` trait: per-node `execute_node` instead of a whole graph | Borrowed, reshaped |
| Weights placed in device buffers at load; ops follow their weights; never host-copied during execution | `register_weight` at load + name→ptr lookup in `execute_node` | Borrowed |
| Device buffer pool, alloc/free hot path | `CudaBackend` pool with a byte-length free list; `alloc_fresh` for split staging | Borrowed |
| Enqueue during compute; synchronize only at scheduler boundaries | `execute_node` launches on the one stream; `synchronize()` at split boundaries | Borrowed |
| CUDA Graph: warm up twice, capture the third run, replay keyed per graph, invalidate on pointer change | `(uid, node range)` key, 2-run warmup, `pool_gen` invalidation, launch-once at close | Borrowed |
| Capture disqualifiers (host syncs, arch floor, env off-switch) | No syncs/readbacks inside a window; `MINFER_NO_CUDA_GRAPH=1` | Borrowed |
| Replay requires stable buffer addresses across steps | `GraphCache` keeps the allocator (and pool pointers) alive across decode steps | Borrowed |
| int8 tensor-core quantized GEMM (MMQ) | The r-series MMQ line: pad40 transposed A planes, fused quantize producers, raw-byte NB-BT kernels | Borrowed in spirit, own kernels |
| Flash-attention tiling | decode split-KV attention, batched verify attention, FA-style tiled prefill attention | Borrowed in spirit, own kernels |
| Fusion pass patterns (`ggml_cuda_try_fuse`) | minfer's `FusionPass` + build-time fused nodes; CUDA implements `SwiGLU`, `AddRmsNorm` (#1189), `FusedQKV`, `QkvBiasRopeStore`, `FusedFFN` | Diverged (graph-level fusion) |
| Multi-GPU split, NCCL, VMM pool, cuBLAS paths, `graph_optimize` reordering | — | Deliberately skipped |
| Abort-on-capture-failure | logs, disables graphs for the session, continues with direct launches | Diverged (chosen) |

The one llama.cpp idea still on the table as a step function is the **q8_1 GEMM-prologue fusion**
(see `CUDA_OPTIMIZATION.md` §1.4); everything else in the campaign is closed or sub-bar.

---

## 4. Design

### 4.1 `CudaBackend` lifecycle and state

`with_layout()` resolves the device singleton, **creates the instance's own non-blocking stream**
(issue #188; a device that cannot give one gives no backend), snapshots the engine's KV element type
(`crate::cuda::layout_of`), reads the two graph gates (`MINFER_NO_CUDA_GRAPH=1` →
`GraphMode::Disabled`; `prefill_capture` defaults ON unless `MINFER_NO_PREFILL_CAPTURE=1`), and
starts with an empty pool. `Drop` binds the stream, frees every pool pointer, the positions scratch,
the cross-backend staging and every captured graph exec, then destroys the stream.

State groups:

| Group | Fields | Lifecycle |
|---|---|---|
| Device + KV policy | `state`, `kv_f16` | fixed at construction |
| Pool | `pool`, `free`, `pool_gen` | grows on demand; `free_buffer` only recycles; `alloc_fresh` bypasses the list for split staging; `pool_gen` bumps on every allocation |
| Positions | `pos_scratch`, `pos_memo`, `exec_gen` | one scratch per source input, grown on demand; `pos_memo` reuses each input's conversion while its `(exec_gen, pool_gen)` matches; growth bumps `pool_gen` to force re-capture |
| Capture | `graph_execs`, `graph_runs`, `capturing`, `graphs_mode`, `prefill_capture` (all on the instance's own stream) | see §4.8 |
| Trace | `cap` | pinned async D2H staging, see §4.7 |

Pool rules worth restating because they carry correctness weight:

- **Exact byte-length reuse only** — `alloc_buffer` scans `free` for `pool[id].bytes == size * 4`.
- **`free_buffer` never frees** — a persistent KV region must survive rebuilds, and the pool keeps
  device memory for the next graph. Only `Drop` returns memory to the driver.
- **`alloc_fresh`** exists for split-boundary staging: ids in the free list are still referenced by
  `node_to_buf` and physically live during the execute that follows.
- **Out of memory (OOM) is not a panic.** `cuda_malloc` logs and returns null; the null buffer fails
  cleanly at execute time (`ptr_of`). Panicking is forbidden because it would poison the shared
  scratch maps and the device-entry token (the legacy path) for every other user.

### 4.2 Backend trait mapping

| Trait method | CUDA implementation |
|---|---|
| `name()` | `"cuda"` |
| `supports_op(op, dtype)` | §4.3 table |
| `supports_fused(fused)` | `matches!(fused, FusedOp::SwiGLU | FusedOp::AddRmsNorm)` — #1189's CUDA-only decode residual-add rule is the second variant (`COMPUTE-GRAPH-DESIGN.md` §5.2) |
| `alloc_buffer` / `free_buffer` / `alloc_fresh` | §4.1 rules |
| `execute_node(node, in_bufs, out_buf, kv_pair)` | wraps `execute_node_inner`; on `Err` with an open capture window it calls `abort_capture` first (§4.8) |
| `read_host(id)` | **`None`** — a staged D2H cannot return a borrowed `&[f32]` from `&self`; the allocator's `copy_to_cpu` arm calls `copy_to_host` instead |
| `write_host(id, data)` | size-checked H2D; small inputs go through the pinned async ring (§4.7) |
| `synchronize()` | clears the MMQ cache, bumps `exec_gen` and drops the positions memo, then `close_capture_or_sync()`; the non-blocking `retire()` does the same |
| `graph_replay(uid, range, nt_hint)` | §4.8 state machine |

### 4.3 Eligibility

`supports_op` is f32-activation only (`dtype != DType::F32` ⇒ `false`) and answers:

- **Unconditionally supported**: `Input`, `Add`, `Mul`, `Silu`, `SwiGLU`, `RmsNorm`, `QkNorm`,
  `MatMul`, `Attn`, `KvcacheStore`, `KvcacheLoad`, `View`, `Reshape`, `Permute`, `GetRows`,
  `FusedQKV`, `QkvBiasRopeStore`, `FusedQkvNorm`, `FusedFFN`.
- **Conditional**: the fused epilogues (`FusedQKV`, `QkvBiasRopeStore`, `FusedQkvNorm`) stay neox-only;
  the standalone `RoPE` takes the layout as a parameter (`style`: neox or interleaved, [#735]) so a
  Llama 3.x file rotates on the device.
- **Everything else** (`Scale`, `Softmax`, `BatchMatMul`) stays on CPU — and so does every fused
  arm on a CPU-only engine, because no fused op has a CPU kernel.

Two layers of checks are deliberately *not* in `supports_op`:

1. **Weight/quant eligibility is a model-level, all-or-nothing gate** (`weights_on_cuda`, §4.6). A
   layer whose weights are not all registered in a kernel-supported type keeps the whole graph on CPU
   rather than creating a partial-GPU split. The whitelist for matmul weights is
   Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K/F32; the embedding (`tok_embd`) additionally has its own
   type list because it is gathered, not multiplied.
2. **Shape and feature invariants are enforced in `execute_node`** and return `Err` — never a silent
   fallback. Guards include: `transpose_b` unsupported; quantized matmul `id % 32 == 0`; `RmsNorm`/
   `QkNorm` dim a nonzero multiple of 4 (the float4 kernel); attention `nkt == n_head_kv * hd`,
   `hd == hd_kv`, `hd` a multiple of 4 in 1..=128, `n_head % n_head_kv == 0`; the fused decode nodes
   `nt == 1`; the fused epilogues' rope neox (the standalone `RoPE` takes either layout); `KvcacheStore`'s output buffer must be the K region; a missing declared
   norm weight is an error.

### 4.4 Execution dispatch

`execute_node_inner` opens with one stream-lock acquisition and a cache rule:

> The MMQ A-quantize memo is valid only across **consecutive** `MatMul`/`FusedFFN` nodes, the
> `FusedQkvNorm` arms whose internal matmul is the unfused chain's `MatMul`, `Op::FusedQKV`, and
> no-op `Op::View`
> nodes; every other node kind clears it (`clear_mmq_cache`). `FusedFFN` is in the preserve set
> because its input is the FFN-norm output whose pre-quantized plane the fused producer just
> recorded.

Since [#1109](https://github.com/yusiwen/minfer/issues/1109) the **mixed-quant** `FusedQkvNorm`
node joins the preserve set too: its three internal matmuls are the unfused chain's three `MatMul`
nodes, so the first one must hit the pad40 plane the preceding `attn_norm` recorded. Since
[#1135](https://github.com/yusiwen/minfer/issues/1135) the **homogeneous concat** arm joins it on
f32/f16 KV: its single internal matmul is the unfused chain's one `MatMul`, and with the plane
preserved it skips the standalone quantize the pre-#1135 concat arm paid. The packed q8_0 KV
concat arm keeps its clear-then-quantize behaviour (and its two-`rms_norm` +
`attn_rope_store_q8_0` chain); Metal implements its own concat arm.
Since [#1189](https://github.com/yusiwen/minfer/issues/1189) `Op::View` is in the preserve set:
a view is a no-op alias (D1), so it writes nothing and a recorded plane stays valid across it. The
memo is keyed by the source pointer, so a zero-offset view keeps that pointer and its `y` consumers
hit the plane a fused decode producer recorded. A non-zero offset (the residual window of the
two-input `Op::RmsNorm`) changes the pointer, so a consumer of the window misses and quantizes
from its own address. That is what lets the decode residual-add fusion rewrite `Add -> RmsNorm` in
place without paying a standalone quantize (`graph/add_rms.rs`: the add slot becomes the two-input
norm with output `[2*d, 1, 1, 1]`, the norm slot the residual window or a zero-offset `y` view).
The Qwen3 builder declares the shared `cells` input before every fused layer's pre-norm that
keeps the plane (the mixed arm and the f32/f16 concat arm; not Metal or packed q8_0).
`cells` is I32, hence CPU-assigned, and a lazily created `Input` node between the pre-norm and the
fused node would be a CPU/CUDA split boundary whose `retire` clears the `MmqCache`, costing the
first fused layer a standalone quantize the unfused chain does not pay.
Since [#1190](https://github.com/yusiwen/minfer/issues/1190) `Op::FusedQKV` (Qwen2's homogeneous
concat decode spine) is in the preserve set: its internal concat matmul is the unfused chain's
single QKV `MatMul` and must hit the plane the preceding pre-norm recorded at `in_bufs[0]`. Its
epilogue (`attn_bias_rope_store` / `attn_bias_rope_store_q8_0`) reads the q|k|v concat output and
the positions/cells inputs, never the activation plane, so the preserve holds for f32/f16 and
packed q8_0 KV alike (the next `Attn`/`KvcacheLoad` node clears the cache as before). The Qwen2
builder creates `cells` lazily, so layer 0 of a homogeneous-first model still has that CPU split
between its pre-norm and `FusedQKV` and keeps one standalone quantize/token. The precreate fix is
[#1193](https://github.com/yusiwen/minfer/issues/1193) (the Qwen3 builder already does it, #1135).
Since [#1194](https://github.com/yusiwen/minfer/issues/1194) the **unfused feed-forward network
(FFN)** `Op::SwiGLU` decode arm writes the pad40 plane too: the two-input producer
(`swiglu_f32_quant_pad40`) writes `dst = silu(gate) * up` and its pad40 q8_0 plane in one launch and
records the plane against `dst`, so the following `ffn_down` `MatMul` hits the `MmqCache` instead of
launching a standalone
quantize. `Op::SwiGLU` is **not** in the preserve set itself: the node's own cache clear runs
before it executes (the window reset a graph needs before the new producer), and the recorded
plane then survives across the following `MatMul` (which is in the set). The decode arm is
`rows == 1 && dim % 32 == 0` and honours `MINFER_NO_DECODE_A_FUSE=1` (falling through to
`swiglu_f32` with no plane recorded).

| Op | CUDA path | Picking conditions |
|---|---|---|
| `Input`, `KvcacheLoad` | no kernel | host-filled / the output *is* the persistent K region |
| `View`/`Reshape`/`Permute` | `copy_d2d` identity | — |
| `GetRows` + `Embed` meta | `embed_rows_on_gpu` (per weight type, incl. the padded Q6_K layout and, since #141, a dedicated f16 gather) | weight registered; type via the model gate |
| `GetRows` + no meta | `gather_rows_f32_on_gpu` | the G3 tail-row gather |
| `Add` / `Mul` | `add_f32` / `mul_f32` | input element counts must match |
| `Silu` | `copy_d2d` if not aliased, then `silu_f32` in place | in-place alias rule |
| `SwiGLU` | producer-fused `swiglu_quant_swz` (q8_0 panel, mode 1) or `swiglu_quant_nw`/`swiglu_quant` (K-quant) for prefill → decode `swiglu_f32_quant_on_gpu` (`swiglu_f32_quant_pad40`, #1194) → `swiglu_f32` | prefill `rows >= 16 && dim % 256 == 0` plus the MMQ gate set and `MINFER_MMQ_A_FUSE` mode; all-q8_0 consumers take the `fused_a_q80` arm, K-quant (Q4_K/Q5_K/Q6_K) transposed consumers the existing arm with mode 2 only inside `fused_a_kquant_skip`; plane OOM degrades mode 2 → 1 → unfused; decode `rows == 1 && dim % 32 == 0 && !MINFER_NO_DECODE_A_FUSE` (fuses the pad40 plane the following decode MMVQ group hits) |
| `RmsNorm` | prefill producer-fused `rms_norm_quant_swz` (q8_0 panel, mode 1) or `rms_norm_quant_nw`/`rms_norm_quant` (K-quant) → decode `rms_norm_quant_on_gpu` → `rms_norm` | prefill `n >= 16 && d % 256 == 0`; decode `n == 1 && d % 32 == 0 && !MINFER_NO_DECODE_A_FUSE`; all-q8_0 consumers use `fused_a_q80`, K-quant consumers take mode 2 only inside `fused_a_kquant_skip` |
| `QkNorm` | `rms_norm` with `d = hd` over the flat `[nt*nh, hd]` view | `hd % 4 == 0`, nonzero, divides the element count |
| `MatMul` | `matmul_f32_ptr_layout` + optional `add_bias_f32` | see the family table below |
| `RoPE` | `copy_d2d` if not aliased, then `rope_f32` (neox) or `rope_f32_interleaved` (#735, selected by the node's `style`) | `hd` even |
| `KvcacheStore` | `store_kv_f32` / `store_kv_f16`, or `store_kv_q8_0` for a packed cache (K then V), per `kv_layout` | `out_buf == k_id`; `nt = elems(K_in)/nkt`; the rows are the `cells` input (C6) — device data, not re-validated against `n_ctx` here (the allocator's `kv_cells_for_seq` and `fill_input_i32` own that). The packed store maps one thread to one `(row, 32-element block)` and uses the CPU's quantizer, so both backends write the same bytes |
| `Attn` | **f32/f16**: `nt == 1` → `gqa_attn_split` (since [#851](https://github.com/yusiwen/minfer/issues/851) the hd-64 f16/f32 partial runs four KV cells per warp and the combine computes the per-split weights once per head; [record 221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md)); since [#1200](./cuda_optimization_steps/237-attn-split-live-sibling.md) the **causal f16 hd==128** `nt == 1` split takes a host nkv **regime** from the #862 positions plane-row hint (`max(position)+1` = `nkv`) and launches only the live sibling of the D3-4 L1 dual dispatch (regime 0 keeps both for an unknown bound, an explicit window and the direct kernel drivers; the packed q8_0 launcher kept both until [#1201](./cuda_optimization_steps/239-packed-hybrid-regime.md), which extends the regime to it), and the regime is part of the captured-graph identity; since [#1228](https://github.com/yusiwen/minfer/issues/1228) the causal f16 hd==128 **incumbent** arm (regime 1) runs as one fused launch (`gqa_attn_split_fused`: one 1024-thread block per head, one warp per split, the 32 partial rows in shared memory and the same combine body including the #1185 pad40 epilogue; [record 245](./cuda_optimization_steps/245-attn-split-fused-launch.md)), with `MINFER_NO_ATTN_FUSE=1` keeping the partial+combine pair for A/B; regime 0 and the regime-2 hybrid keep the pair; `1 < nt <= 16` on f16 → `gqa_attn_split_batched`; otherwise the prefill gate `nt >= 2 && hd ∈ {64,128} && !MINFER_NO_FA_PREFILL` → the FA prefill (`fa_prefill_kv`, f16 tile staging, one instantiation per head dim since #845), falling back to `gqa_attn_f16kv` (f16) or `gqa_attn_f32` (f32). **q8_0** (C4 S2b): `nt == 1` → `gqa_attn_split_q8_0` (the 1-warp split-K body; since [#848](https://github.com/yusiwen/minfer/issues/848) hd==128 also runs a packed sibling of the 4-warp hybrid behind the same `rpw_gate` — [record 222](./cuda_optimization_steps/222-hd128-packed-hybrid.md) — and since [#1201](./cuda_optimization_steps/239-packed-hybrid-regime.md) the same host regime selects the live packed sibling); every other `nt` → the same FA prefill, whose staging dequantizes each packed block into the f16 tile (#144; hd 64 joins at #845) — except a *causal* prefill with more than one query tile (`nt > FA_TQ = 64`), which stages the layer's window **once** into an f16 plane (`dequant_kv_q8_0_f16`, #858) and then runs the f16 instantiation over it; `MINFER_NO_KV_STAGE=1` reverts that to the per-tile repeat, and one tile or a windowed mode keeps it by construction. Since #862 the plane is sized by the **window** the allocator announces at fill time (`max(position) + 1`, bucketed to 256 rows and capped by the region) rather than the arena, and a budget guard (`allocplan::kv_stage_admitted`, 1/8 of free device memory) can refuse it — the refusal is the per-tile route, and a growth bumps `pool_gen` so a captured prefill re-captures. The f16 body itself double-buffers its KV tile staging where the SM's shared-memory budget allows it (#865: at the 64-row tile hd 64 only, 27,648 B/block; the 128-row tile of record 119 made the block count register-bound at one per SM, so both head dims afford the pair, hd 128 at 69,632 B — the budget, not the latency, decides). The general layout-tagged `gqa_attn_f32` is the documented fallback (and the only packed prefill for a head dim the FA body does not instantiate) | the attention guards of §4.3; the batched verify path is bitwise-equal per position. A packed cache must therefore refuse `--spec-draft` (`spec::SpecEngine::new`); since #845 a packed hd-64 prefill is on the tuned FA route too, at the f16-tile tolerance class |
| `Attn` **windowed** (`explicit_span`) | the same entry points, instantiated with `CAUSAL = false`; `bound` carries `[lo, hi)` pairs (`bound[t]` = `lo`, `bound[nt + t]` = `hi`) instead of `positions`, and every per-row limit must come from `hi`. All three window modes are instantiated per layout | `cuda_windowed_attention_matches_causal_for_long_windows` sweeps `(nh, nk, hd)` × `n` × `start` × **both KV dtypes**; `cuda_map_window_matches_the_span_over_the_same_rows` sweeps all three layouts (f32/f16/q8_0) over the same rows. The then-named `fa_prefill_f16kv` used `bound[t]` (the window's `lo`) as the causal limit until 2026-09-19, which made every non-zero-start prefill attend to a single row — see `ARCHITECTURE-EXECUTION-PLAN.md` §14 row 0 |
| `FusedFFN` | concat `matmul_f32_ptr_layout` + in-place `swiglu_quant_off`/`swiglu_f32_off` | `nt == 1`; offset fuse when `n % 32 == 0` |
| `FusedQKV` | concat matmul over `[wq\|wk\|wv]` + `attn_bias_rope_store` (sources `[x, positions, cells]`) | `nt == 1`, neox, even `hd`; concat weight + 3 biases registered; KV pair present. `positions[0]` ropes q/k, `cells[0]` addresses the four KV writes (C6), so the node is valid for a run that does not start at cell 0 |
| `QkvBiasRopeStore` | `copy_d2d` for q + `attn_bias_rope_store` over three separate matmul outputs (sources `[q, k, v, positions, cells]`) | `nt == 1`, neox, even `hd`; 3 biases registered; same positions/cells split |
| anything else | `Err("cuda: op ... has no kernel ...")` | — |

**MatMul family selection** (`matmul_f32_ptr_layout` in `cuda.rs`):

- **Prefill GEMM** when `(nt >= 9 || MINFER_SMALL_M_GEMM=1) && id % 32 == 0 && !MINFER_NO_PREFILL_GEMM`
  and the type is quantized: the promoted int8 **MMQ** path (`MINFER_MMQ`, default on) — pad40
  pre-transposed A planes, fused producers, raw-byte NB-BT tensor-core kernels for q4_K/q6_K/q5_K
  and the 32-value legacy formats q4_0/q4_1/q5_0/q5_1 (Q5_K's raw-decode B arm is default-on since
  #1022 phase 1 on whole 256-k blocks; the legacy raw-NB arm is default-on since phase 2 and since
  #1068 also covers non-256 tails — whole 32-value block K with zero-padded last k-tiles, as does
  the Q8_0 panel; the optional
  `MINFER_MMQ_Q5K_DSC` plane — opt-in, MatMul weights on MMQ-capable devices only, #1031 — selects
  the DSC=true arm); else the f16 **wmma** GEMM (or the
  persistent f16 weight cache / `MINFER_FUSED_B` dequant-in-GEMM).
- **Decode / small batch**: per-type **MMVQ** (dp4a over q8_0 activations) for `nt == 1` with
  shape gates, `_multi` variants for `nt 2..8`, and f32-activation kernels otherwise. Q4_1/Q5_1
  have f32 kernels only. **Q5_0 joins the raw-22B MMVQ family (#1111)**: `nt == 1` at `id >= 256`
  and `nt 2..8` at `id >= 2048` (`id % 32 == 0`; `MINFER_NO_Q50_MMVQ=1` reverts), reading the raw
  blocks with 2-byte-half loads and no optional plane; F32 weights use
  `f32_f32_matmul_vec`/`_scalar`.
- **Q5_K decode kernel shape table (#1110)**: after the shape gate, q5_K picks between the v1
  32-element sub-block kernel (`id/32` active lanes) and the v2 64-element pair kernel (`id/64`
  lanes) with the pure predicate `q5k_decode_uses_v1` (`src/cuda/methods/dispatch.rs:259`):
  `id % 256 != 0 || id <= Q5K_V1_MAX_ID`, where `Q5K_V1_MAX_ID` (`src/cuda/methods/dispatch.rs:208`)
  is 8192. Both the `nt == 1` and `nt 2..8` q5_K wrappers call
  `q5k_use_v2` (`src/cuda/methods/mmvq.rs:985`), which is `mmvq_v2(id) && !q5k_decode_uses_v1(id)`,
  so single-token and multi-token keep the same kernel per shape. Measured on GB10, v1 is
  1.07–1.17× faster per launch at the 7B `id = 3584` shapes and 1.16–1.34× at Qwen3-0.6B ids
  1024–3072; the 7B homogeneous-layer `ffn_down` shape `(od=3584, id=18944)` is the 1.9 % exception
  where v2 wins, so `id > 8192` keeps v2 ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)). q4_K/q6_K are unchanged
  (q4_K's and q6_K's dense split-plane paths still run ahead of `mmvq_v2` in their decode wrappers),
  and `MINFER_MMVQ_V1=1` still forces v1 where that gate applies. v1 and v2 share the q8 activations
  and integer dp4a and differ only in lane mapping and float accumulation order (tolerance class,
  not bitwise).
- **Q4_K decode dense split-plane (#1151)**: a registration-time sibling plane per row
  `[qs: nbe*128 B][sc: nbe*16 B]` (32-byte-aligned row stride, `id % 256 == 0`, charged to the
  optional-plane cap and skipped silently on a card that cannot hold it; record 228). A 64-element
  pair's 32 qs bytes become one aligned 32-byte load (`LDG.E.ENL2.256` on sm_121) and its 16-byte
  header one `uint4`; the per-pair math and the accumulation/reduction order are the raw v2 / r8
  kernels' verbatim, so the decode output is **bitwise** (no new tolerance class — unlike the q5_K
  v1/v2 pair above). The pure table `q4k_dpl_uses_r8` (`src/cuda/methods/dispatch.rs`) picks the
  half-warp `q4_k_q8_mmvq_r8_dpl` for `id <= 1024` (including `k` at `od = 1024`, where the raw r8
  gate is off) and the one-row `q4_k_q8_mmvq_v2_dpl` above. `MINFER_Q4K_DPL=0` drops the plane and
  restores the raw path; a map miss (`id % 256 != 0`, budget skip, allocation failure) does the
  same. The plane is MatMul-only (an embedding-only `token_embd.weight` gets none, #1116) and is
  built only on the measured GB10 tier (`device_tier::q4k_dpl_available`: the 32-byte qs load is
  one `LDG.E.ENL2.256` there); A2000 and other unmeasured tiers return at the tier gate before the
  budget query, so their existing plane set, Q4_K floor 2048 and raw path are unchanged (the A2000
  7B smoke showed the budget-order alternative: 69 partial admissions displaced 80 `q4k_dsc` and
  42 q6_K planes into skips for an unproven gain; [ADR-0086](adr/0086-the-q4k-decode-dense-split-plane-is-built-on-the-measured-gb10-tier-only.md)).
- **f16 weights (#141)**: `f16_f32_matmul_vec` when `id % 8 == 0`, else `f16_f32_matmul_scalar` — for
  every `nt`, because f16 is not an MMQ *format* (MMQ streams quantized bytes) and the f16-wmma path
  is the `MINFER_MMQ=0` fallback for the quantized types, not an f16-weight kernel. The weight bytes
  stay 2 B/element **on the device**: there is no registration-time dequant to f32, so the memory the
  f16 file exists to save is actually saved (a 0.5B f16 GGUF registers 942.4 MiB of device weights;
  ~1.9 GiB if it were dequantized). The kernel converts in-register with `__half22float2` and uses
  fused multiply-add (FMA) instructions against the f32 activations, so the accumulation is f32 like
  every other CUDA matmul. Both launchers read their own launch return through the #147 helpers and
  return non-zero → `Err`, rather than
  joining the unchecked `<<<>>>` sites of [#162](https://github.com/yusiwen/minfer/issues/162). The
  f16 **embedding** gather is `embed_rows_f16` (one thread per output element); without it, the
  all-or-nothing `weights_on_cuda` check would drop a converted f16 GGUF to the CPU over its
  `token_embd` alone.
- **bf16 weights (#208, the CUDA half)**: the exact sibling of the f16 pair — `bf16_f32_matmul_vec`
  when `id % 8 == 0`, else `bf16_f32_matmul_scalar`, and `embed_rows_bf16` for the embedding. The
  promotion is cheaper than f16's: bf16 is f32's top 16 bits, so the vec kernel loads 8 elements as
  one `uint4` and shifts each word (`b2f(bits) == __uint_as_float(bits << 16)`, **exact** — no
  rounding at all, unlike the quantized types), while the scalar kernel shifts one word per element.
  The launchers are their own (`launch_bf16_f32_matmul` / `launch_embed_rows_bf16`), each reading its
  own launch return through the #147 helpers, so a failed launch is an `Err` at the call site. The
  same two design decisions as f16 apply and for the same reasons: the weights stay 2 B/element on
  the device (the f16 bullet above carries the measured figure — the f16 twin's number — where a
  dequantized copy would be ~1.9 GiB), and a bf16 prefill does **not** enter the int8 MMQ GEMM
  (quantized types only; MMQ streams quantized bytes and bf16 is not a format). bf16 is registered by
  the shared `models::weight_reg::cuda_weight_reg` rule, so both architectures admit it in one place;
  `cuda::concat_rows` has **no** 2 B/element arm, so the `attn_qkv` / `ffn_gu` concat copies are not
  registered and the bf16 graph runs the unfused matmul chain. The exactness gate is
  `cuda_backend::tests::weights::cuda_bf16_matmul_matches_the_exact_shift_reference` (both launcher
  arms, bitwise against `f32::from_bits(bits << 16)`) and
  `cuda_backend::tests::weights::cuda_bf16_embed_gather_matches_the_exact_shift_reference`; the
  placement/real-model gate is `f208_bf16_weights_run_on_the_cuda_device` (169 bf16 matmul + 1 embed
  nodes all on CUDA; device vs CPU max |Δlogit| 7.82e-5 / 4.24e-6 relative, bar 0.01 / 1e-3, greedy
  identical). The Metal twin is [#208](https://github.com/yusiwen/minfer/issues/208)'s other half and
  landed separately (PR [#323](https://github.com/yusiwen/minfer/pull/323)), which widened the Metal
  registration arm to `matches!(ttype, F32 | F16 | BF16)`; see
  `METAL-BACKEND-DESIGN.md` §4.4.
- **Bias** is applied by `add_bias_f32` after the GEMM; its last argument is the **row count** `nt`
  (the kernel maps one block row per token).

**The MMQ gate family.** Nine flags decide whether the promoted MMQ path is taken, each **on unless
set to `0`**: `MINFER_MMQ` (the path itself), `MINFER_MMQ_RAW` (the raw-byte tensor-core kernels),
`MINFER_MMQ_RAW_NB` (their NB-transposed variant), `MINFER_MMQ_A_TRANSPOSE` (the transposed-A
quantize prepass), `MINFER_MMQ_Q6K_NB` (the Q6_K NB kernel), `MINFER_MMQ_Q5K_NB` (the Q5_K
raw-decode NB kernel, #1022 phase 1), `MINFER_MMQ_LEGACY_NB` (the Q4_0/Q4_1/Q5_0/Q5_1 raw-decode
NB kernel and its mode-1/mode-2 producer map, #1022 phase 2), `MINFER_Q6K_DPL` (the dual-plane
Q6_K decode kernel) and `MINFER_Q4K_DPL` (the dense split-plane Q4_K decode kernel, #1151).
`MINFER_MMQ_Q5K_DSC` is an explicit opt-in (default off; #1031 kept the default memory-neutral):
it registers the Q5_K `W_dsc` f32-pair plane (the Q4_K r59 mechanism) for Q5_K **MatMul** weights
on an MMQ-capable device and selects the DSC=true Q5_K raw arm. Without it, or on a `token_embd`
embedded only for lookup (a separate `output.weight` exists), or on a device whose raw-NB kernel
cannot run, no plane is registered. After the consumer-aware skip the plane is **91.00 MiB** on
0.6B and **1.292 GiB** on 7B Q5_K_M (the 7B Q5_K `token_embd`, 129.94 MiB, is skipped; 0.6B's
is Q6_K). The #1031 memory/gain trade and the A2000 cap interaction are in record 184 §5 and
ADR-0085. `MINFER_MMQ_A_FUSE` picks the producer-fused A quantize: `0` off, `1` fused, `2`
(the default) fused *and* skipping the f32 output write for the K-quant transposed producers,
degrading to `1` while any window reader
(`MINFER_GRAPH_DUMP`, `MINFER_DUMP_DIR`, `MINFER_TRACE`, live viz) is active. The r28–r60 measurements
behind the defaults are in `CUDA_OPTIMIZATION.md`; since [#769](https://github.com/yusiwen/minfer/issues/769)
the flags are `EngineConfig` fields (`src/config.rs`), not environment reads at the dispatch sites, so
a library consumer can set them from code and the eight are no longer invisible to
`scripts/check_env_vars.py` — the dynamic `mmq_gate_on(name)` helper was the one place a `MINFER_*`
read could hide from the ledger.

The q8_0 panel producers are a separate arm (#1002): `ComputeGraph::fused_a_is_q80_only` allows
`rms_norm_quant_swz` / `swiglu_quant_swz` and, since [#1005](https://github.com/yusiwen/minfer/issues/1005),
the causal attention prefill's `Q8OUT` epilogue only when every consumer is a Q8_0 MatMul. They
write record 174's `qa8`/`sda` plane, and the following panel GEMM consumes the plane through the
`MmqCache`; a mixed consumer group stays unfused. The attention epilogue adds the plane from a
bank-padded f32 stage in the freed K/V shared memory: causal f16 KV runs it directly, and causal
packed q8_0 KV runs it directly on the per-tile route or after the once-per-layer f16 staging route;
windowed prefill keeps the ordinary path. Record
[180](./cuda_optimization_steps/180-q80-attn-output-fusion.md) carries the bank-conflict and
shared-memory measurements.

Since [#1081](./cuda_optimization_steps/198-pad40-attn-output-fusion.md) the same causal FA
epilogue also writes the K-quant/legacy **pad40_t** activation plane for the attention
output. `fused_a_pad40` admits an attention producer only when its strict direct/contiguous
consumer window is entirely CUDA raw-NB Q4_K/Q5_K/Q6_K or legacy MatMuls with
`in_dim == n_head*hd`; the whole-256 window is the skip-eligible subset
(`fused_a_pad40_skip`). Mode 2 compiles out the f32 output and records `dead_write`; mode 1
keeps it. The following `attn_output` MatMul hits the `MmqCache` entry, removing the standalone
`quantize_q8_0_pad40_t` launch on both A2000 and GB10. The eight pad40 instantiations
(hd 64/128 × f16/q8_0 × mode 1/skip) are prewarmed and hd-128 opt-in'd. Since
[#1084](./cuda_optimization_steps/199-pad40-attn-output-tail-fusion.md) the epilogue also
zero-fills the padded tail chunks `[nchunk, nchunk_pad)` for non-256 attention widths
(e.g. Qwen2.5-0.5B hidden 896: 28 chunks padded to 32), matching the standalone prepass
byte-for-byte. That zero-fill lives in four new mode-1 `PAD40TAIL=true` instantiations
(hd 64/128 × f16/q8_0), selected by the mode-1 launcher when `(n_head*hd) % 256 != 0`; the eight
whole-256 instantiations emit no tail code and keep the #1081 SASS/register allocation exactly.
`fused_a_pad40` now unions the whole-256 window with a legacy-only tail window (strict
direct/contiguous consumers, Q4_0/Q4_1/Q5_0/Q5_1, `in_dim == n_head*hd`, raw-NB gates on); tail
nodes never enter `fused_a_pad40_skip`, so a global mode-2 request still runs them as mode 1 (f32
output written), and the skip launcher keeps its whole-256 gate. Mixed/whole-256 K-quant and Q8_0
consumers are unchanged.

Since [#1006](https://github.com/yusiwen/minfer/issues/1006), the same producers can also skip their
f32 output write (record [181](./cuda_optimization_steps/181-q80-skip-f32.md)): `_nw` q8 kernels and
a `SKIP_F32` `Q8OUT` template remove only the f32 global stores. The runtime skip gate is separate
from the K-quant `mmq_a_fuse_mode` (whose `nb_bt_only` condition an all-q8_0 model does not satisfy);
it requires mode 2, no legacy prefill and no debug/trace/dump/live readers. The backend's
`fused_a_q80_panel` map is built from `direct_matmul_consumer_window` (every direct consumer a plain
MatMul in the immediately following nodes), and requires each consumer to be on CUDA with a q8_0
weight and a registered pad48 plane, and the producer not to be a graph output. Any miss falls back
to mode 1; the `dead_write` cache guards remain the same-window backstop. The analogous K-quant
mode-2 window is hardened in record
[182](./cuda_optimization_steps/182-kquant-skip-window.md): `fused_a_kquant_skip` requires the
producer not to be a graph output, the direct/contiguous MatMul group, and every consumer to be a
CUDA, non-transposed Q4_K/Q5_K/Q6_K MatMul with `in_dim % 256 == 0` and a registered weight, or an
eligible legacy Q4_0/Q4_1/Q5_0/Q5_1 MatMul when `MINFER_MMQ_LEGACY_NB` is on (record
[185](./cuda_optimization_steps/185-legacy-raw-decode.md)). Since
[#1072](./cuda_optimization_steps/197-a2000-06b-q5k-mode2.md) Q5_K joins the K-quant window while
`MINFER_MMQ_Q5K_NB` is on (the Q5_K_M mix is Q5_K + Q6_K, both NB-BT); with that gate off a Q5_K
consumer falls back to mode 1. The per-node effective mode falls back
to mode 1 outside that set; the `dead_write` guards stay as the backstop. Mode 2 also requires
`mmq_raw_kd == 8` ([#1017](https://github.com/yusiwen/minfer/issues/1017)): at any other
`MINFER_MMQ_RAW_KD` the Q4_K NB consumer path drops to native requantize, so the global gate
degrades to mode 1.

The mode-1 transposed-A map is widened for legacy consumers by
`legacy_raw_group_ready` (all consumers eligible legacy CUDA MatMuls when
`MINFER_MMQ_LEGACY_NB` is on), so a legacy producer writes the q8_0 plane and
the following raw-NB GEMM skips its own prepass; producers outside the strict
legacy window keep mode 1 and still write the f32 output. Since
[#1074](./cuda_optimization_steps/195-05b-tail-p3-fusion-staging.md) the fused
RMSNorm/SwiGLU producers also write the padded `nchunk_pad` plane for whole
32-value-block tails (legacy mode 1 only; the mode-2 consumer and weight gates
stay whole-256), and the `TAIL8` specialization handles the 8-mod-16 row stride
of Q4_0/Q5_0 tails without changing full-256 codegen. The Q5_K phase-1 and
legacy phase-2 staging/decode shapes are recorded in
[184](./cuda_optimization_steps/184-q5k-raw-decode.md) and
[185](./cuda_optimization_steps/185-legacy-raw-decode.md).

Since #1065 (record
[196](./cuda_optimization_steps/196-7b-q40-centering-full-staging.md)) Q4_0/Q5_0
nibble centering uses an exact SIMD Within A Register (SWAR) sequence instead of `__vsubss4` (the
same bytes, preserving #1039's raw==generic bitwise parity, with fewer pre-MMA
instructions), and whole-tile Q4_0 shapes use a `FULL` staging specialization
with no runtime tail branches; Q5_0 keeps the tail-capable staging because
`FULL` measured slower on 0.6B Q5_0. Q5_1 also keeps the runtime-tail body: #1072's
`FULL` LEG4 experiment measured 0.9920× on A2000 Q5_1 (a regression) and was
rejected; Q5_1's residual is attributed to the raw kernel and the common
attention-output prepass (record [197](./cuda_optimization_steps/197-a2000-06b-q5k-mode2.md)).

### 4.5 Allocator and scheduler integration

- `GraphAllocator::supports` priority is **Metal → CUDA → CPU**; `enable_cuda()` mirrors
  `enable_metal()`. On a CUDA-only host the practical effect is CUDA first.
- **KV compaction (C3) is not a node op** — it is the `Backend::copy_cells` trait method, called by
  `GraphAllocator::kv_defrag` between forwards. CUDA implements it with `kv_move_rows`: one block,
  rows walked **ascending when `dst_row <= src_row` and descending otherwise** (C7b — a compaction
  slides a run down into the gap below it, and growing a run can move one up), with a
  `__syncthreads()` between rows, because the ranges may **overlap** in either direction and
  device-to-device `cudaMemcpyAsync` is documented undefined for overlap. No staging buffer, no second
  pass. The launcher returns non-zero on a contract violation and the Rust side turns that into an
  `Err`, so the allocator fails the compaction **before** it renumbers any run. It runs on the
  backend's own stream, so it is ordered after the previous forward's kernels.
- KV regions are created by `ensure_kv` on the layer's assigned backend, so with CUDA assignment the
  per-layer K/V regions live in the CUDA pool and `KvProvider::kv_pair` returns pool ids that
  `execute_node` resolves to device pointers. `init_kv_cache` is bypassed.
- Cross-backend values go through the allocator's staging path: a pinned device-to-host (D2H) copy
  via `copy_to_cpu`, then a pinned host-to-device copy via `write_host`, into a buffer allocated
  with `alloc_fresh` on the consumer's backend.
- The scheduler syncs at split boundaries (`sync_backend` → `CudaState::sync()`), which is also where
  a pending capture window closes. In practice the post-7e③ graph is a **single CUDA split** for
  Qwen2/Qwen3 (embed gather and tail gather are on device), so there are no per-step cross-backend
  copies at all; splits appear only in synthetic or intentionally mixed graphs.

### 4.6 Model wiring

Both architectures use the same shape (Qwen2 shown; Qwen3 mirrors it):

```
cuda_on  = CudaState::get().is_some() && weights_on_cuda(model)     // #[cfg(feature = "cuda")]
metal_on = metal_available() && weights_on_gpu(model)
CParams.gpu = metal_on || cuda_on
```

- **`weights_on_cuda`** is the all-or-nothing gate: every graph-referenced tensor must be registered
  (`has_weight_of_size`) and, for matmul/embedding tensors, of a kernel-supported type. On failure it
  prints `CUDA GATE: weight '<name>' (type <t>) has no CUDA kernel or is not registered` and the
  model runs entirely on CPU. Since 7e③ `tok_embd` is gated like every other weight (the embedding
  gather is on device); its own type list is F32/Q4_0/Q8_0/Q4_K/Q5_0/Q5_1/Q6_K/Q5_K.
- **Registration happens in the loader**, not in `register_graph_weights` (which fills the CPU
  registry only): `cuda.register_weight` per tensor, `register_weight_q6k_padded` for Q6_K,
  `register_weight_q80_p32` for the q8_0 split plane, and the `_exp`/`_dsc`/`__dpl` planes under
  their gates. The loaders also build the fused concat weights with `cuda::concat_rows` and register
  them: `blk.{i}.attn_qkv` (Qwen2 and, since #200, Qwen3 — the same block, Q6_K repack included) and
  `blk.{i}.ffn_gu` (both models, gated on `nf <= 16384`).
- **Concat availability**: `qkv_concat_available` / `gu_concat_available` use the **metadata-only**
  `cuda::concat_rows_feasible` probe on the CUDA arm, because rebuilding the concat bytes during graph
  construction measured a ~920 ms stall per decode graph build (Qwen3's `gu_concat_available` keeps
  its eager `cuda::concat_rows`: its concat is built once per layer at load either way).
- **Fused nodes per model**: Qwen2 builds `FusedQKV` (concat class) or `QkvBiasRopeStore` (mixed-quant
  class, CUDA-only) for decode QKV, and `FusedFFN` when `nf <= 16384`. Qwen3 builds `FusedFFN` and,
  since #200, `FusedQkvNorm`: one concat matmul + two in-place `rms_norm` launches (q rows at offset 0,
  k rows at `nqt`, so the norm is bitwise the unfused `Op::QkNorm`) + the no-bias
  `attn_rope_store*` epilogue (f32/f16 or packed q8_0). Since
  [#1135](https://github.com/yusiwen/minfer/issues/1135) the CUDA f32/f16 concat arm folds the
  per-head norms, the no-bias rope and the store into the same `attn_norm_rope_store_f32` launch
  the mixed arm uses: one concat matmul + one epilogue = **2 launches/layer** (5 → 2 on MMVQ
  decode tiers, 4 → 2 on the f32-kernel tier), bitwise the unfused chain. The packed q8_0 KV concat
  arm keeps the pre-#1135 chain (two in-place `rms_norm` launches + `attn_rope_store_q8_0`), and
  Metal's concat arm is unchanged. Since #1109 the same node also takes a **mixed-quant** descriptor:
  three separate matmuls into the q|k|v sections of the output buffer, then one
  `attn_norm_rope_store_f32` launch that folds both per-head norms (shared `minfer_rms_norm_*`
  helpers, so bitwise `rms_norm_f32`), the no-bias rope (`minfer_rope_pair`) and the K/V store. That
  is 9 launches → 4 per mixed layer for Qwen3-0.6B Q4_K_M (q4_K q/k + q6_K v; 14 of its 28 layers;
  the other 14 are homogeneous q4_K and take the concat class). That mixed arm is CUDA-only,
  f32/f16 KV and hd 128 only; a packed q8_0 cache keeps the unfused chain. The node takes the
  `cells` input, so a CUDA Qwen3 keeps the fused chain under an explicit span exactly as Qwen2
  does; Metal's arm keeps the pre-C6 single-sequence gate.
- **FusionPass** receives the enabled backends in its `Vec<&dyn Backend>` (F4:
  `GraphAllocator::fusion_backends`) and its node → index map is
  `GraphAllocator::fusion_backend_index`, so the SwiGLU rewrite is gated by CUDA's own
  `supports_fused` and the two cannot drift apart. The pre-F4 hand-built vector and its
  `b.name() == "cuda"` position lookup are gone.
- The dump/debug tags in `forward_cached` are backend-agnostic (`MINFER_GRAPH_DUMP`;
  `MINFER_REBUILD_TRACE=1`, Qwen2 only). `MINFER_CUDA_DEBUG` was a device-layer trace on the legacy
  `layer_gpu` surface; [#240](https://github.com/yusiwen/minfer/issues/240)/[#241](https://github.com/yusiwen/minfer/issues/241) deleted that surface, so the knob and its per-node syncs
  (`debug_sync`) are gone — the graph path's `CudaState::sync()` is the remaining drain point.

### 4.7 Memory, residency and staging

**Residency.** Weights are uploaded at load and never copied during execution; only activations,
positions and logits cross PCIe (tiny for decode). Quant-specific registrations trade device memory
for speed: the Q6_K padded repack (224-byte slots), the q8_0 p32 split plane (≈ +94% of that
tensor's bytes), the q6_K `W_exp` dense plane (~1.52 GB on 7B), the q4_K/q6_K `W_dsc` f32-pair planes
(~1.46 GB), and the D4-4 q6_K dense split plane. Each has an opt-out gate (§5, env-gate reference in
`CUDA_OPTIMIZATION.md` Appendix A). The complete class table, sizes and defaults are in
[MEMORY-POLICY-DESIGN.md §1.1](./MEMORY-POLICY-DESIGN.md); the current weights+planes totals and
prefill/decode table are in README Performance / record 214 (7B Q8_0 totals now record 206).

**KV layout.** The persistent K/V regions keep their f32 IR shape, but the store/attention kernels
run one of three layouts, tagged by `crate::cuda::KV_LAYOUT_F32/F16/Q8_0` — the same `0/1/2` codes
`KvFormat` uses, and a host contract the kernels are templated on (`int LAYOUT` in the
`src/cuda/kernels/*.cu` KV/attention translation units (TUs)):

- `KV_LAYOUT_F32` — one f32 per element;
- `KV_LAYOUT_F16` — one f16 per element in the first half of the f32-shaped region
  (`kvformat::auto_device_format` selects it when `n_layers × n_kv_embd >= 8192`, the 7B class, and
  `MINFER_CACHE_TYPE=f16` overrides). Its **snapshots are restorable since [#130](https://github.com/yusiwen/minfer/issues/130)**:
  the session container records the type in its header flags (`FLAG_F16`, C5 S3), so an
  auto-f16 model's `--slots-file` / `--session` companion is no longer refused on load;
- `KV_LAYOUT_Q8_0` — packed 34-byte Q8_0 blocks, one cell rounded up to whole f32 words
  (`MINFER_CACHE_TYPE=q8_0`, C4 S2b).

Every KV address is formed in **bytes**: `kv_row(base, cell, row_bytes)` names a cell and
`kv4<LAYOUT>(row, elem) -> float4` is the one load idiom — the old `float4` load for f32, the old
two-`__half2` pair for f16 (both bit-identical to the pre-C4 instantiations), and for Q8_0 the f16
scale plus four quants of block `elem/32`. A 4-element group never straddles a block because a KV
head's base is `hd`-aligned and `hd % 32 == 0` (`ensure_kv`'s packed-width check). The kernels take
`const void* k/v` plus `size_t row_bytes`, and the launchers take the layout as an `int`.

`CudaBackend` holds that `int` in its `kv_layout` field, and `kv_row_bytes(nkt)` derives the stride
(`nkt*4`, `nkt*2`, or `KvFormat::Q8_0.row_bytes(nkt)`). The packed store is `store_kv_q8_0`, whose
quantizer is the CPU's scalar/AVX2 step for step (`amax/127`, `id = 1/d`, f16 scale, round-ties-even; #1033), so both backends store
the same bytes. Before C4 S2b this was a `bool` that mapped anything not exactly `f16` to f32: it
would have addressed a packed region as f32 rows, the silent corruption the layout tag exists to make
impossible.

**Per-engine scope ([#99](https://github.com/yusiwen/minfer/issues/99), completed by
[#153](https://github.com/yusiwen/minfer/issues/153)).** #99 made the KV *format* per engine for the
model, the graph builder (`CParams::kv_format`), the allocator and the CPU kernels; #153 finished the
device half. There is **no** `cuda::KV_LAYOUT` static any more. The engine's resolved `KvFormat`
(including the GPU auto policy, which `kvformat::resolve` now folds in from the model dims) reaches
`CudaBackend` through `GraphAllocator::set_kv_format` (and `enable_cuda` builds a fresh backend from
the same stamp), so `CudaBackend::kv_layout` is the only source the dispatch reads. `cuda::layout_of`
/ `format_of` are the one binding between `KvFormat` and the foreign function interface (FFI) tag.
The launchers already took the tag as an argument; what was process-wide was the value. Two engines
in one process therefore run their own layouts, and the captured-graph key carries the tag (below),
so an exec instantiated for
one layout cannot replay for another. `models::load_model_configured` no longer restates anything.

**All three backends keep the format per engine.** Metal joined in [#44](https://github.com/yusiwen/minfer/issues/44)
part (b); the decision and the deleted process-wide symbols are in [ADR-0005](adr/0005-metal-becomes-a-first-class-backend.md)
and [ADR-0006](adr/0006-kv-format-is-a-per-engine-gate.md), and the Metal detail is `docs/METAL-BACKEND-DESIGN.md`.

**Host transfers.**

- **H2D fills** go through a lazy ring of 8 × 2 MiB pinned slots (`write_input_async`): the Rust slice
  is copied into a slot and the `cudaMemcpyAsync` is queued; same-stream ordering guarantees the
  consumer kernels see the data. A ring wrap retires in-flight copies with one stream sync; an
  oversized input is chunked through the ring slots, and a failed `cudaHostAlloc` keeps a stream-ordered
  pageable `cudaMemcpyAsync` (never a blocking legacy-default-stream copy; #1040).
- **D2H readbacks** use a single grow-on-demand pinned buffer (`PinnedBuf`), pre-grown to 4 MiB at
  first prefill because the lazy `cudaHostAlloc` showed up as a 0.78 ms tail malloc at the logits
  readback. `MINFER_NO_PINNED_READBACK=1` reverts to pageable copies.
- **Device memory is not host-readable by plain memcpy on GB10** — a host probe that dereferences a
  device pointer faults. All D2H goes through `cudaMemcpy` staging (`copy_to_host`).
- **Trace/viz** uses `CaptureStaging`: one pinned buffer (128 MiB ceiling) into which each captured
  node's output is queued as a stream-ordered async D2H right after its launch, drained with a single
  sync at the split boundary. Node outputs above the ceiling fall back to the per-node synchronous
  copy.

**Caches.** The MMQ A-quantize memo (consecutive-window rule above), the per-input positions→i32
conversion memo (#1142), and the optional persistent f16 weight cache (`w16_cache`, enabled when
quantized matmul weights ≥ 2 GiB and MMQ is off) are all execution-window caches with explicit
invalidation points rather than long-lived state.

The positions→i32 memo keys on the input buffer id and reuses that input's converted scratch pointer
while the conversion still belongs to the current `(exec_gen, pool_gen)`: one scratch per source
input, so `positions` and `attn_span` never clobber each other (the `4c52802` bug; the D3-7 memo's
single shared scratch is why it was removed), and each input converts once per execution window
instead of once per consumer. Invalidation: `exec_gen` advances and the memo clears in `synchronize()`
and `retire()` (the same window boundary that clears the MMQ cache); `write_host_window` drops the
entry of the input it overwrites; a capture window clears the memo so the conversion kernel is
always recorded (a memo hit is not captured; replay re-executes the recorded conversion against the
input's fresh contents); and a `pool_gen` bump — positions-scratch growth, prefill staging-plane
growth, or a pool allocation — invalidates hits.

### 4.8 CUDA Graph capture and replay

`graph_replay(uid, range, nt_hint)` is called by the scheduler once per split, before its node loop.
The state machine:

1. `graphs_mode != Enabled` → direct launches.
2. An open capture window of our own → direct launches (a nested replay would be CUDA-invalid; the
   graph is single-split today so this is unreachable).
3. A stored exec for `(uid, range)` with a **matching `pool_gen`, `kv_layout` and decode-attention
   regime** → `cudaGraphLaunch`; on launch failure, disable graphs for the session and fall back.
4. A stored exec with a **different `pool_gen`** (pointer layout may differ), **a different
   `kv_layout`** (the recorded kernels were instantiated for the old tag — `store_kv_f16` vs
   `store_kv_q8_0`, the layout-tagged attention), **or a decode-attention regime that no longer
   matches the current `positions` bound** (since #1200 the causal f16 hd-128 split — and since #1201 the packed q8_0 hd-128 split — launches only
   the sibling live at that bound, so a capture made below `H4W_MIN_NKV = 1921` holds the incumbent
   only and must be re-captured once the bound crosses 1921, and vice versa) → destroy it, drop the
   warmup counter, re-warm. #153 added the `kv_layout` term; `set_kv_layout` also invalidates eagerly
   when a stamp moves, so the lookup check is the second line of defence. #1200 added the
   `attn_regime` term (`CapturedGraph::attn_regime` + `attn_regime_captured_ok`); #1201 widened `decode_attn_regime` to the packed q8_0 layout through the same field; a regime-0 capture
   (dual launch, or no dual-dispatched node) is compatible with every bound.
5. Warmup: executions 1 and 2 of a key run direct launches (llama.cpp warms up twice); a one-shot
   prefill never reaches capture.
6. On the third execution, if `nt_hint.map_or(true, |nt| nt == 1 || prefill_capture)`, the backend
   opens a capture window on **its own stream**, in `cudaStreamCaptureModeThreadLocal` (§2.4) — no
   process-wide lock, because no other backend shares this stream. The gate means decode-shaped
   graphs always capture; prefill-shaped graphs capture only when `prefill_capture` is on (default
   **ON** since R3-B; `MINFER_NO_PREFILL_CAPTURE=1` opts out).
7. The window closes at the split's `synchronize` → `close_capture_or_sync`: end capture, instantiate,
   **launch once** so the step still produces output, cache the exec at the current `pool_gen` and
   `kv_layout`, then sync. A failure destroys the exec, logs loudly, and disables graphs for the
   session.

Replay correctness rests on stable addresses: pool ids never move memory, `copy_across` rewrites the
same staging buffers each step, and the positions scratch pointer is embedded in captured execs.
Growing it bumps `pool_gen` and forces re-capture. The capture window opens with the positions memo
cleared, so each input's conversion kernel is recorded in the graph; replay re-executes it against
the input's fresh contents.

Two interactions are part of the contract:

- **Trace/viz disables replay.** The scheduler skips `graph_replay` entirely while `MINFER_TRACE` or
  live viz capture is active, because per-node host readbacks inside a capture window are illegal.
- **A node error inside the window aborts it** (`abort_capture`): end capture without launching,
  destroy the exec, disable graphs, sync. Later steps run direct-launch with graphs disabled; the
  aborted step's outputs were never produced and are consumed as-is: there is no poisoned-error
  mechanism, and the code says so explicitly.

### 4.9 GPU safety (CUDA edition)

The hard rules live in `docs/GPU_SAFETY.md` (CUDA section); this is how the backend implements them:

1. **Errors are errors.** Guards return `Err` naming the node and the blocking values; the scheduler
   aborts. There is no mid-run CPU fallback.
2. **No sync inside an active capture window.** The 7e② incident — a temporary sync wrapper that
   produced garbage only with graphs on — is the recorded reason. Debug reads go through the
   boundary.
3. **D2H always through staging** (GB10 device memory is not host-readable by plain memcpy).
4. **A latched error is never blamed on the kernel that just ran.** `sync()` polls
   `cudaGetLastError` + `cudaStreamSynchronize`; the first reports whatever an *earlier* call on the
   thread latched, so its message names the observer and the `cudaGetErrorName` symbol and says it is
   not attributed to a kernel (the error is counted and cleared, not dropped). The two origins behind
   the old phantom "kernel launch error: 1" were a rejected `cudaFuncSetAttribute` and
   `cudaGraphDestroy` called on a `cudaGraphExec_t` — both fixed at their call sites by #145, and the
   remaining unchecked sites of the same class (every MMQ dynamic-smem opt-in and launch, the
   prefill-GEMM launcher's own launch, and `graph_end_capture_to_exec`'s `cudaGraphDestroy`) by
   #147. #162 then removed the class entirely: **every** `<<<>>>` in `src/cuda/kernels/*.cu` reads its own
   error, so a latched error at `sync()` is by construction an error no site read (a non-launch API
   call), never an unattributed launch.
5. **A return value that gates a later launch is read where the call is made.** Every dynamic-smem
   opt-in goes through `minfer_smem_optin`: an over-limit request is skipped with the reason, any
   other failure is named and cleared at the call site and the launch is **refused** (a launch over
   an un-opted-in dynamic smem cannot succeed). Every launch goes through `minfer_launch_ok`, whose
   immediately-following `cudaGetLastError` is a launch check because `minfer_launch_prelude`
   cleared (and reported) any latch that predates the launch. The sync poll is the backstop for a
   *missed* site, not the place to diagnose one; #147's `issue147_tests` gates inject a real failure
   at every one of the sites and assert the named report, the refusal and a clean latch.
   **#162 states the per-op severity in the helper** (the plan's #162 record holds the site census): `minfer_launch_ok` is required — it
   records a sticky failure that `CudaBackend::execute_node` turns into an `Err` naming the site (one
   Rust-side check, not one per launcher, so the op never proceeds on a stale output) — while
   `minfer_launch_ok_opt` only names and clears for a path with a **documented fallback** (the MMQ
   fast paths, the fa-prefill smem fallback, and the int-returning launchers whose Rust caller already
   decides). Both levers are data: `minfer_launch_block` (an illegal block geometry) and
   `minfer_launch_smem` (an over-limit dynamic smem request) make the *real* launch fail.
6. **Same-stream ordering is the async-fill contract**; the pinned ring syncs on wrap and never
   hands a slot back early.
7. **Weight-registry ownership**: name+size reuse only for the **same model** (the registry carries
   the model's fingerprint from `GgufModel`); a same-name+size registration from a different model
   replaces the entry, as does a different-size one, with a deliberate, bounded leak (a live
   captured graph may still reference the old buffer).
8. **Device limits are queried at runtime** (SM count, compute capability, free memory); the only
   hardcoded shape knowledge is the compiled target list and the documented kernel invariants.

---

## 5. Implementation Phases

### 5.1 Phase 7 (7a–7e)

| Phase | Content | Status |
|---|---|---|
| 7a | Skeleton + wiring: `CudaBackend` struct/pool/trait impl, allocator arms, `enable_cuda`, `supports()` priority; `execute_node` handles only `Input` | ✅ |
| 7b | Per-op execution + parity tests: full dispatch; un-`allow` the used device-layer methods; launch error checks | ✅ |
| 7c | Model wiring + E2E: CUDA gate + `weights_on_cuda`, FusionPass backend index, legacy KV pre-alloc removal | ✅ |
| 7d | CUDA Graph capture/replay: `uid` population, device-derived attention bound, capture state machine, replay hook in the trait/scheduler | ✅ |
| 7e① | CPU-path residual diagnosed as a path-identity artifact (cross-backend f32 reduction order), not a bug; gates switched to greedy equality on CUDA builds | ✅ |
| 7e② | Vectorized q4_K/q6_K kernels + Q6_K padded repack: 7B decode 8.4 → 26.4 tok/s (3.1×) | ✅ |
| 7e③ | Embed + generic `GetRows` on device: prefill/decode become a single CUDA split (no cross-backend copies) | ✅ |
| 7e④ | F32×F32 matmul kernels; F32-weight models participate in CUDA | ✅ |
| 7e⑤ | `FusedFFN` on CUDA (`concat_rows` + `swiglu_f32_off`); `CParams.fuse_ffn` decoupled from the QKV gate; 0.5B +10%, Qwen3-0.6B +4% | ✅ |
| 7e⑥ | Async H2D input fill through pinned staging; Q8_0 prefill GEMM shape-gated (8c) | ✅ |
| 7e⑦ | Docs + cleanup: per-item `#[allow(dead_code)]` with reasons, release build warning-free | ✅ |

### 5.2 After Phase 7

The optimization campaign is indexed in `docs/CUDA_OPTIMIZATION.md` §0 and expanded in
`docs/cuda_optimization_steps/`. For the design record, its eras and what each one changed in the
backend or its graph integration:

| Era / workstream | Backend impact | Step docs | Representative commits |
|---|---|---|---|
| Phase 8 foundations (8m–8p, 8e) | wmma f16 prefill GEMM, FA-style tiled prefill attention, decode-start stall elimination, persistent f16 weight cache, decode MMVQ | 02–06 | `ba3f317`, `cdc6599`, `cb66fca`, `65b686c`, `2992f57`, `b7b8e73`, `1298cb2`, `1d28235` |
| Phase 8 correctness/coverage (8a–8q) | KV f16, shaped Q8_0 GEMM, split-K attention, Q5_K/Q5_1/Q5_0 kernels, the F32-matmul latent bug, llama baseline | 78, 79 | `f7b0036`, `69a27c5`, `a5af60f`, `b959ec9`, `acca28f`, `9f419f9` |
| R1–R4 + P5 | R1 int8 MMQ, R2 MMVQ weight streaming, R3-A1 single-split prefill (`tail_ids` at the graph head), R3-A2 pinned D2H, R3-B prefill capture default ON, R4 decode split attention rewrite | 07–11 | `40e97c9`, `6df3245`, `029a9a4`, `a213c89`, `761e236`, `70f57db`, `86ca78c` |
| q4_K MMQ line (r5–r37) | Staging-shape search → raw-byte NB kernels → quantize-transpose prepass; the int8 tensor-core prefill path | 12–40 | `d440d16`, `774a116`, `0957a08`, `bfe6bba`, `851a896`, `ba977bf` |
| q6_K + FA + promotion (r38–r60) | q6_K BT kernel, FAP2 register softmax, shared-A dedup, fused producers, `W_exp`/`W_dsc` planes; the verified gate set promoted default-on (1.080×) | 41–64 | `75aabb9`, `d38744d`, `87a75a3`, `cf1ed4b`, `910d967`, `83fee77`, `4cf7c74`, `36a481f`, `57edcf6` |
| Decode campaign D1–D4-4 | Split-K decode attention, hybrid rpw dispatch, fused decode A-quantize, D4-2 correctness fix, D4-4 q6_K dense split plane | 65–76 | `a5af60f`, `22336b2`, `3230b2b`, `b31084c`, `ffce151` |
| D5 → D5-R speculative decoding | New `forward_graph_cached` consumer: draft nt=1 chain + target verify at nt=d+1; verify attention bitwise-equal per position; adaptive depth | 80–104 | `a6b7cf3`, `c3d4bb1`, `0fe132f`, `5471680`, `b3e5dab` |

The retired `CUDA-FOLLOWUP-PLAN.md` was consolidated into step docs 78/79 (commit `ace6242`); its
residual open items are listed in `CUDA_OPTIMIZATION.md` §1.4.

---

## 6. Risks and Open Questions

The plan's original risk table, with its resolution:

| # | Risk | Status |
|---|---|---|
| 1 | Host-scalar `nk` baked into captured graphs → stale attention window | **Resolved**: the causal bound is derived from the device positions buffer inside the attention kernel; no host scalar crosses, and the v1 positions readback never existed in the graph path |
| 2 | Sync/readback inside a capture window corrupts capture | **Resolved**: replay is skipped under trace/viz; `abort_capture` handles node errors; the 7e② incident is recorded in `GPU_SAFETY.md` |
| 3 | `store_kv` layout vs allocator KV region layout mismatch | **Resolved**: KV roundtrip tests (`cuda_rope_kv_attn_roundtrip`, `cuda_kv_f16_roundtrip_attn`) |
| 4 | Legacy default-stream implicit sync is load-bearing | **Resolved**: explicit `sync()` before every D2H |
| 5 | Pool never shrinks → VRAM high-water mark | **Accepted**: same policy as CPU/Metal; `Drop` frees; documented |
| 6 | Q5_K/F32-weight models silently fall back to CPU | **Mostly resolved**: Q5_K/Q5_1/Q5_0 and F32 matmul kernels landed; the gate remains all-or-nothing and logs the failing tensor |
| 7 | RoPE kernel is neox-only | **Resolved** ([#735](https://github.com/yusiwen/minfer/issues/735)): `rope_f32_interleaved` is a separate kernel so `rope_f32` stays bit-identical to the fused epilogue's `minfer_rope_pair`; the standalone node takes either layout, the fused epilogues remain neox. Device parity: `cuda_rope_matches_the_scalar_reference_in_both_layouts`; both paths call the explicit `minfer_rope_rotate` FMA helper since #1034 |
| 8 | No CUDA CI | **Open, deferred** (8h②): device-gated tests skip gracefully; GB10 is the reference bench |
| 9 | F32-activation CUDA vs Q8_0-activation CPU logits differ by design | **Accepted**: gates use greedy-text equality + tolerance classes, never cross-path bitwise |

Newer, still-standing items:

| Item | Status |
|---|---|
| End-of-capture failure leaves that step's outputs undefined (loudly logged, graphs disabled) | **Accepted**: effectively unreachable (no host syncs/readbacks in the window); there is deliberately no re-execution path |
| Weight-registry different-size replace leaks the stale buffer | **Accepted, bounded** by distinct (arch, tensor) shapes; freeing would break live captured graphs |
| Planes cost ~3.27 GB on 7B for the promoted prefill path | **Documented**, per-plane opt-out gates available |
| Open performance leads (q8_1 GEMM-prologue fusion, `rms_nw` roofline, small-od re-tile, fused `ffn_gu`, FA deep-opt) | Tracked in `CUDA_OPTIMIZATION.md` §1.4 and the step-doc index; all sub-bar or step-function |

---

## 7. Verification

### 7.1 Device test suite

`src/graph/cuda_backend.rs` carries the device suite in 11 `tests/<topic>.rs` files; the device
layer's own gates live in `src/cuda.rs`. Both are device-gated: tests skip when no CUDA device is present.
Categories and the invariants they pin:

- **Capture / replay** — `cuda_graph_replay_bit_parity`, `cuda_prefill_shaped_graph_never_captures`,
  `cuda_multisplit_capture_bit_parity`, `cuda_prefill_capture_defaults_on`,
  `cuda_prefill_capture_bit_parity_pp16_pp300`, `cuda_capture_abort_on_error`,
  `cuda_graph_recaptures_on_pool_gen_change`, `cuda_graph_generation_replay_parity_real_model`,
  `cuda_capture_staging_order_and_fallback`; the device-layer gate
  `cuda_graph_exec_destroy_leaves_no_latched_error` (#145: destroying the `cudaGraphExec_t` must not
  latch an API error) and the env-gated `cuda_sync_surfaces_a_latched_error_as_latched`.
- **Pool / allocator / host transfer** — `cuda_pool_roundtrip`, `cuda_pinned_readback_roundtrip`,
  `copy_across_cpu_to_cuda_and_back`, `kv_persistent_regions_survive_realloc`,
  `cuda_scheduler_chain`, `cuda_row_marginal_bench` (env-gated bench).
- **Per-op parity** — elementwise (`cuda_elementwise_parity`), norms (`cuda_norm_parity`), matmuls
  (`cuda_matmul_parity`, `cuda_kquant_matmul_parity`, `cuda_q5_matmul_parity`, and the per-type MMVQ
  parity tests for q4_K/q6_K/q5_K), attention (`cuda_attn_split_decode_parity`,
  `cuda_verify_attention_nt_invariance`, `cuda_rope_kv_attn_roundtrip`, `cuda_kv_f16_roundtrip_attn`),
  embedding gather (`cuda_embed_getrows_parity`), fused FFN (`cuda_fused_ffn_parity`).
- **KV cell movement (C3/C7b)** — `cuda_copy_cells_moves_overlapping_rows_in_both_directions`
  (rows `[1, 4)` -> `[0, 3)` and then `[0, 3)` -> `[1, 4)`, i.e. two of three rows are read *and*
  overwritten in each direction; the whole buffer is compared against the bytes a copy through a
  temporary would produce). The kernel walks the rows in the order the overlap requires — ascending
  when the run slides down, descending when it slides up — and `kvcache::order_moves` fixes that
  order across several runs.
- **Prefill GEMM / MMQ / FA** — `cuda_prefill_mmq_parity`, `cuda_prefill_f16_gemm_parity`,
  `cuda_q4_0_prefill_q8_0_gemm_parity`, `cuda_fa_prefill_attention_parity` (note: causal,
  single-sequence, `start = 0` — the *windowed* FA mask is covered by
  `cuda_windowed_attention_matches_causal_for_long_windows`, which is what caught the
  window-limit fault in the then-named `fa_prefill_f16kv` on 2026-09-19), the byte-exact plane
  tests (`cuda_q6k_exp_dense_byte_exact`, `cuda_q6k_dsc_dense_byte_exact`,
  `cuda_q4k_dsc_dense_byte_exact`), `cuda_prefill_fused_b_bitparity`, and
  `cuda_multi_token_matmul_bitwise` (one nt=3 forward bitwise-equal to three nt=1 forwards). The
  lazy >48 KiB opt-in (#218) has its own gates: `the_gemm_smem_formula_matches_the_kernel_layout`
  (pins `gemm_dynamic_smem_bytes` against the kernel's byte layout — the value-level arm, so a silent
  shrink is seen); `cuda_prefill_smem_optin_is_done_by_production` (a **real** prefill forward makes
  the device read back `opted_in == 1` for `gemm_f16_nt_kernel_t<128,64,false>`, in a fresh process so
  the "not opted in before" precondition is observable); the control arm
  `cuda_prefill_smem_optin_refusal_fails_the_prefill` (`MINFER_TEST_CALL_FAIL=attr:gemm_f16_f16`
  refuses the launch, and the site report names the call and `cudaErrorInvalidValue`);
  `cuda_prefill_smem_lazy_optin_admits_every_launchable_instantiation` (every launchable >48 KiB
  instantiation reads back opted in through production's own `gemm_smem_optin`, and every over-limit
  one is refused without a call); and `cuda_prefill_smem_optin_is_never_set_inside_a_capture_window`
  (a >48 KiB prefill captures, replays bitwise, and `gemm_smem_optin_in_capture_count() == 0` proves
  the opt-in ran before the window opened). Plus `the_latched_error_message_never_blames_a_kernel`.
  #147's `issue147_tests` module adds
  `the_graph_destroy_failure_message_names_the_matching_destructor` (pure; the injection matcher itself
  moved to `testfail::tests::the_matcher_is_exact_and_comma_separated` in
  [#171](https://github.com/yusiwen/minfer/issues/171)) plus the three
  `cuda_issue147_*` deliberate-failure gates (device; env-gated behind `MINFER_TEST_ISSUE147=1`, which
  arms `MINFER_TEST_CALL_FAIL` per site): every dynamic-smem site names its failed opt-in and refuses
  the launch, every launch site names its failed `<<<>>>` and refuses, and the destroy site names a
  failed `cudaGraphDestroy` and leaves no latch.

Model-level CUDA coverage:
`cuda_conversation_multiturn_reuse` (Qwen2) asserts that an incremental multi-turn session reusing
the decode graph and appended KV produces the same turn-2 text as a fresh conversation that
re-prefills. `graph_logits_match_forward_real_model`'s comparison helper switches to greedy-token
equality when a CUDA device is present (the 7e① path-identity artifact). The Metal-only tests
(`fused_qkv_matches_unfused_decode`, `fused_qkv_norm_matches_unfused_decode`, `graph_metal_*`) skip
on a Linux CUDA build; `fused_qkv_norm_matches_unfused_decode_on_cuda` is the #200 arm of the Qwen3
one. Since #1135 it runs on three engines (f16, f32 and packed q8_0 KV) and checks the concat
topology and launch model (2 launches/layer on f16/f32, old 5 on packed), four greedy decode
steps' bit-identical logits and, for f16/f32, all layers' K/V cell payloads against `fuse_qkv:
false`. `mixed_quant_fused_qkv_norm_matches_unfused_decode_on_cuda` is the #1109 mixed-quant arm:
on Qwen3-0.6B Q4_K_M (f16 and f32 KV) it checks the decode topology (14 mixed + 14 concat
`FusedQkvNorm`, mixed 4 + concat 2 = 84 QKV launches, the packed-q8_0 fallback graph),
bit-identical prefill/decode logits, and bit-identical per-layer K/V cell payloads against
`fuse_qkv: false`.

### 7.2 Acceptance gates

| Phase | Gate |
|---|---|
| 7a | alloc/copy roundtrip + `copy_across`; plain (non-CUDA) build untouched, zero nvcc |
| 7b | all per-op parity tests; 0.5B Q4_0 full model: CUDA greedy text == CPU greedy text |
| 7c | E2E table (0.5B / 0.6B / 7B) with throughput; disable-env negatives; graph reuse across decode steps |
| 7d | replay bit-parity; re-capture on `pool_gen` change; long-generation parity; graphs-off A/B identical greedy text |
| 7e+ | per-lever A/B, recorded in `CUDA_OPTIMIZATION.md` and the step docs |

The campaign's verification methodology and its transferable lessons are in
`docs/cuda_optimization_steps/77-verification-methodology.md`: the five-gate chain (parity ×3,
greedy-32 identity, interleaved A/B medians with a +1.5% whole-prefill bar, the device suite, the
ncu/nsys/SASS protocol). Read it before running any A/B on this engine. Two standing measurement
rules: never quote llama-bench long-context throughput as an attention target without an ncu
byte-count or a llama-cli recall cross-check, and an end-to-end max|Δlogits| ≈ 0.38/0.39 is the
inherent class of any accumulation-order change — argmax + greedy divergence + A/B are the
operative gates.

Suite baselines in the campaign records: the Phase-7e entries say "144/0 (CUDA parallel + single),
130/0 plain"; the decode campaign's later rows reach `187/0/3`. The non-CUDA baseline on the current
tree is 145 passed / 0 failed / 3 ignored. Run `cargo test --release` for the plain suite and
`cargo test --release --features cuda` on a device.

### 7.2a Profiling on dgxspark (`ncu` / `nsys`)

The reusable recipe, so the next session does not re-derive it (recorded 2026-09-27, GB10 sm_121,
CUDA 13.0, driver 580.178.04):

- **`ncu` is installed but not on `PATH`.** The binary is
  `/usr/local/cuda-13.0/bin/ncu` (2025.3.1). `which ncu` finding nothing means the directory is not
  on `PATH`, not that the tool is missing — use the absolute path.
- **A normal user cannot collect counters here** — `RmProfilingAdminOnly: 1` makes `ncu` fail with
  `ERR_NVGPUCTRPERM`. **`sudo` collects** (passwordless on dgxspark); no module parameter change and
  no driver reload is needed. Record "collected as root; module parameter unchanged".
- **`sudo` changes `HOME` to `/root`,** so the model cache under `/home/yusiwen/.cache/minfer/models`
  is invisible to a `sudo`-launched binary. Pass absolute model paths
  (`MINFER_BATCH_TEST_MODEL=/home/yusiwen/.cache/...`, or the path on the command line) or use
  `sudo -E`. A "model not found" under `sudo` is this, not a missing file.
- **Build as the normal user first, then attach `ncu` to an already-built binary.** `ncu` does not
  write repository files, so `target/` stays `yusiwen`-owned; if a `sudo` run does leave a root-owned
  file, `chown` it back before the next `cargo` build.
- **Some metrics are `n/a` on GB10/sm_121** — `dram__bytes.sum` among them (the integrated-memory /
  DGX Spark form exposes no classic DRAM counters). Confirm a metric name exists with
  `ncu --query-metrics` first, prefer the SM / instruction / L1 / L2 families, and treat a metric you
  actually collected as the only evidence; `n/a` is not a number.
- **Collect targeted, not whole-run.** Counter replay is slow: filter with `-k regex:<kernel>` and
  bound it with `--launch-count`, rather than replaying a full `bench`.
- **A `-k` regex must match ncu's base kernel name, not the demangled signature.** ncu lists the
  available kernels by base name (`gqa_attn_split_partial`, no template arguments), so a regex that
  includes `<` — e.g. `-k 'regex:gqa_attn_split_partial<'` — matches nothing and ncu prints an
  "Available Kernels" list instead of collecting (`No kernels were profiled`). Anchor it
  (`-k 'regex:gqa_attn_split_partial$'`) so sibling kernels (`..._combine`, `..._bt`) are excluded
  rather than eating into `--launch-count`. Recorded by #202, which lost one collection to this.

`nsys` stays the cheap, always-available instrument for per-kernel durations
(`nsys profile --trace=cuda --cuda-graph-trace=node ...` — without `node`, kernels launched from a
replayed CUDA graph are traced as one graph and never appear individually, which silently hides the
whole decode path).

### 7.3 Recorded verifications — #145, #147, #141, #165, #167

These five are per-ticket verification records, and their durable home is the plan's ticket section
(`docs/ARCHITECTURE-EXECUTION-PLAN.md`, one section per ticket). What their gates *assert* is stated
where it belongs, not here: the failure-injection seam in `docs/GATE-CONTRACT.md`
([#171](https://github.com/yusiwen/minfer/issues/171)), the launch-return rules in §4.9, and the `q4_K`
`dsc` admission in §2.3.

The old §7.4–§7.7 and §7.9 headings were folded into this one; §7.8 and §7.10 keep their numbers
because their records are not wholly duplicated — they carry the norm-weight invariant and the
#189 value arm respectively.

### 7.8 The norm weight type is part of the rms_norm invariant

`norm_weight(node, elems)` resolves `CudaState::weight_size(name)` (the registered raw length, the same
convention `has_weight_of_size` uses for a padded Q6_K plane) and requires exactly `elems * 4`, returning
`Err` that names the registered length, the length the kernel reads, the node and "f16-norm". Both callers
pass the dim the kernel uses (`node.out_shape[0]` for `Op::RmsNorm`, `*hd` for `Op::QkNorm`), so the check
is the kernel's own geometry, not a name heuristic. It exists because the CUDA `rms_norm` kernel indexes
the weight as `d` f32 elements regardless, so an f16 (2 B/element) norm weight — which
`minfer quantize --type f16` used to write for every 1-D tensor — would be read past its end.

The gate is device-only (CI has no GPU) and its arithmetic has no CI-covered pure twin: it is one `usize`
comparison against `elems * 4`. It does not make an f16-norm model *loadable* on CUDA — registration still
admits an f16 1-D weight, and the refusal happens at execute time with the node named (the
`Err`-not-fallback rule of `docs/GPU_SAFETY.md`). The verification record (the mutation that made the f16
arm execute, the `compute-sanitizer` output, the suite counts and the #169 end-to-end acceptance run) is
in the plan's #169 section.

---


### 7.10 The S4 map-window A/B: a value arm and a paired sign test

**The defect.** The gate was a **pure stopwatch**: it interleaved matched rounds of the span window and
the map window and asserted the **median of 9 per-round ratios** `<= 1.25x`, which flips once five pairs
are disturbed — and one parallel `#[ignore]`d device run had exactly five above the bar. The verdict was
about how loaded the box was, not about the kernel. The failing transcript, the co-tenant reading and the
bar's #123 provenance are in the plan's #189 section.

**The fix, two halves.**

1. **A value arm first (gate contract rule 1).** Before any timing the gate asserts
   - a **one-row** map window at cell 512 returns exactly that row's V — an absolute value computed on
     the host, not a relation between the two modes (softmax over one key is exactly 1.0, so the kernel
     is the identity on V);
   - a **two-run** map window at cell 512 returns the span's bytes over the same rows, bit for bit — f32
     KV at the decode shape (`nt = 1`), f16 KV at the FA-prefill shape (`nt = 512`). One run is
     indistinguishable to a resolver that reads `(cell, len)` as `(lo, hi)`; two runs, at a non-zero
     base, are not;
   - the map instantiation actually ran, by counted observation rather than the dispatch's own report:
     `testfail::note_checked("cuda_attn_map_window")` is bumped in the launcher
     (`CudaState::gqa_attn_split` / `gqa_attn_kv_prefill`, `src/cuda.rs`), and the gate resets it, runs
     one span call (counter stays 0) and one map call (counter 1). The bitwise arms say *what* was
     computed; the counter says the map path was the thing that computed it.
2. **A paired sign test (gate contract rule 4).** The timing verdict is the **count** of matched pairs
   whose map arm is above `1.25x` its own span arm, and the gate refuses only at **7 of 9** — the
   one-sided sign test at `alpha = 46/512 = 0.090`. A load spike that disturbs a minority (or even a bare
   majority) of pairs cannot decide it; a doubled map cost moves all 9 and does. The bar is unchanged at
   1.25x and the timed fixture is the pre-#189 one, so the recorded margins stay comparable; the round
   count is fixed in advance (`PAIRS = 9`) and every per-round ratio and the refusal count are printed.
   The reproducible mutation is `MINFER_S4_AB_MAP_REPS=2` (`src/cuda.rs::s4_ab_map_reps`), which issues
   every **map-mode** attention launch twice — an implementation mutation, not a test edit.

**Honest scope.** Every number is a local GB10 measurement; CI has no GPU, so its CUDA job only compiles
the harness. The two-run value arms are the gate's *own* fixtures, not the graph path; the graph-path
bitwise coverage stays with `cuda_map_window_matches_the_span_over_the_same_rows` (which sweeps
f32/f16/q8_0 over one/two/three runs and both batch shapes). The `MINFER_S4_AB_MAP_REPS` seam is wired to
the two launches this gate drives (`gqa_attn_split`, `gqa_attn_kv_prefill`), not to the batched split
path. The bar 1.25x is inherited unchanged from #123; this ticket changed the statistic and added the
value arm, and did not widen it. The measured tables (the idle gate and six parallel runs, with every
per-round ratio), the mutation output, the suite counts and the superseded `src/device_entry.rs`
guard note are in the plan's #189 section.


## 8. Out of Scope / Future

- **Not planned** (revisit with a concrete need): cuBLAS/cublasLt, VMM pool, multi-GPU + peer copies,
  `graph_optimize`-style node reordering, Windows, self-hosted CUDA CI, IQ/Q2/Q3 quants.
- **Open leads, all sub-bar or step-function** (details in `CUDA_OPTIMIZATION.md` §1.4): the q8_1
  GEMM-prologue fusion (the identified step change); the `rms_nw` roofline (+0.5–1%); a wave re-tile
  for small-`od` classes (+0.3–0.8%, needs ≤85 registers); a fused `ffn_gu` concat (needs the G5
  `nf <= 16384` gate re-measured); FA deep-opt only with a numerics-order-preserving structure.
- **Inherited Phase-8 ledger**: the shape-dependent q6_K MMVQ idle-tail rule (not started), the CUDA
  CI runner (deferred), and the `/tmp/minfer_phase7/` ledger cleanup (awaiting a decision).
- **Landed since the original plan** and therefore no longer in this list: prefill CUDA-Graph capture,
  FA-style prefill attention, fused decode nodes on CUDA, pinned host buffers, f16 KV, Q5_K/Q5_1/Q5_0
  and F32 kernels.

## Running on a real device — stream ownership and launch checks (moved from `AGENTS.md`)

`scripts/cuda_test.sh` (`cargo test --release --features cuda --lib --bins --tests -- --test-threads=1`) is the only way to run the device-gated tests: CI has **no** GPU and its CUDA job only compiles the harness. Because the device state is a process-wide singleton (`CudaState`), the suite must **run serially** ([#64](https://github.com/yusiwen/minfer/issues/64)). The wrapper selects the test targets only (`--lib --bins --tests`), so the `cuda_graph_diag` example is gated separately by `cargo build --release --features cuda --examples` in `build-linux-cuda` ([#787](https://github.com/yusiwen/minfer/issues/787)). A local run must rebuild the CLI *with* the feature, because a plain `cargo test --release` overwrites `target/release/minfer` with a CPU-only build and silently measures the CPU. `MINFER_DISABLE_CUDA` is presence-checked (`=0` disables CUDA). The per-instance stream, capture-window and scratch design, the #188 probe and its measured table, the launch-return audit (`scripts/check_cuda_launch_returns.py`) and the injection lever (`MINFER_TEST_ISSUE162=1`, which drives every audited launch return through a real failing launch) are §2.4. The retired `src/device_entry.rs` guard is the #240/#241 record in `docs/ARCHITECTURE-EXECUTION-PLAN.md`.

## Decisions governing this document

This page is the *current contract*; the decisions behind it are frozen in the ADR corpus:
- [ADR-0001](adr/0001-inference-runs-through-one-declarative-compute-graph.md) — Inference runs through one declarative compute graph
- [ADR-0002](adr/0002-topology-is-a-function-of-graph-params.md) — Topology is a function of `GraphParams` alone, so `positions` cannot be structure
- [ADR-0006](adr/0006-kv-format-is-a-per-engine-gate.md) — The KV storage format is a per-engine gate, not a process-wide global
- [ADR-0008](adr/0008-gpu-safety-bounded-waits-and-runtime-limits.md) — GPU safety: bounded waits, no early return past a barrier, runtime device limits
- [ADR-0009](adr/0009-a-failure-is-an-error-never-a-silent-fallback.md) — A failure is an error, never a silent fallback
- [ADR-0010](adr/0010-the-identity-gate-bitwise-by-default.md) — The identity gate: bitwise by default, a named tolerance class otherwise
- [ADR-0013](adr/0013-cpu-quantizes-activations-device-reads-f32.md) — The CPU quantizes activations to Q8_0; a device reads f32
- [ADR-0014](adr/0014-a-kv-session-is-a-versioned-file.md) — A KV session is a versioned, checksummed file — never a memory dump
- [ADR-0021](adr/0021-bf16-is-round-to-nearest-even-and-1d-stays-f32.md) — bf16 is a round-to-nearest-even cast, and 1-D tensors stay f32
- [ADR-0030](adr/0030-launch-severity-lives-in-the-helper.md) — Launch severity lives in the helper, not in 120 call sites
- [ADR-0031](adr/0031-capture-runs-in-thread-local-mode.md) — Capture runs in thread-local mode, because Global lets a foreign thread's call join the window
- [ADR-0033](adr/0033-the-cuda-pool-recycles-exact-byte-lengths.md) — The CUDA pool recycles exact byte lengths, never frees, and reports OOM as an error
- [ADR-0034](adr/0034-the-smem-opt-in-is-an-eager-prewarm-by-construction.md) — The smem opt-in is an eager pre-warm by construction, with the lazy path as defence in depth
- [ADR-0035](adr/0035-the-q4k-dsc-plane-admission-is-two-gates.md) — The q4_K dsc plane is admitted by two gates, and the payload test is equality
- [ADR-0036](adr/0036-bf16-gets-its-own-device-kernels.md) — bf16 weights get their own device kernels, not a dtype flag on the f16 ones
- [ADR-0038](adr/0038-the-per-tensor-registration-dispatch-is-one-shared-rule.md) — The per-tensor registration dispatch is one shared rule, not a copy per loader
- [ADR-0085](adr/0085-the-q5k-dsc-plane-is-matmul-only-and-stays-opt-in.md) — The Q5_K dsc plane is admitted only for a MatMul consumer, and stays opt-in
- [ADR-0086](adr/0086-the-q4k-decode-dense-split-plane-is-built-on-the-measured-gb10-tier-only.md) — The Q4_K decode dense split-plane is built on the measured GB10 tier only
- [ADR-0078](adr/0078-a-cuda-weight-is-released-with-its-model-and-a-capture-holds-a-lease.md) — A CUDA weight is released with its model, and a live captured graph holds a lease
