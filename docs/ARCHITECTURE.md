# minfer Architecture

> minfer is a pure-Rust inference engine for large language models (LLMs),
> written from scratch and inspired by llama.cpp, with **no machine learning
> (ML) framework dependencies**. Inference runs through a **declarative compute
> graph**: a builder produces it, a scheduler places each operation on a
> backend, and per-backend kernels execute it. The design follows llama.cpp's
> `ggml_cgraph` and backend scheduler.
>
> This page covers the module layout, the compute-graph pipeline, how the CPU,
> Metal and CUDA backends are layered, quantization, and how to add a new model
> architecture or backend. The pre-graph imperative forward is kept at the end
> as Appendix A.

---

## 1. Design Principles

1. **No ML framework.** Attention, RMSNorm, RoPE (rotary position embeddings),
   SiLU and softmax are hand-written. The engine uses only 5 external crates:
   `rand`, `regex`, `half`, `serde`/`serde_json` and `minijinja`.
2. **Declarative compute graph, not an imperative loop.** The forward pass
   builds a pure `ComputeGraph`, with no side effects at build time. The
   scheduler then assigns backends, fuses operations, allocates buffers and
   executes the graph. This mirrors llama.cpp (`ggml_cgraph` +
   `ggml_backend_sched`) and enables graph reuse, per-op backend assignment,
   export to Graphviz DOT and a clean path to new backends. Design and
   implementation record:
   `docs/COMPUTE-GRAPH-DESIGN.md`.
3. **Bytes-in / bytes-out tensors.** Weight tensors are raw `&[u8]`. SIMD
   (single instruction, multiple data) dot-product kernels (AVX2 / Metal
   shaders) read byte slices laid out exactly like the GGML quantized blocks
   (`repr(C)` in `block.rs`).
4. **Activations stay f32.** CPU matmuls quantize activations to Q8_0 on the
   fly. The Metal backend reads f32 activations directly for every weight type,
   matching llama.cpp's Metal backend.
5. **Backend assignment is a build-time decision, never a silent mid-execution
   fallback.** `supports_op` decides which operations run where. Cross-backend
   transfers happen at split boundaries. Kernel-invariant violations abort
   (`gpu_abort` / `Err`); they never silently fall back to the CPU.

---

## 2. Module Map

| Module | Responsibility |
|---|---|
| `crates/minfer-cli/src/main.rs` | CLI, GGUF load, chat template, **prefill → autoregressive generation loop**, timing |
| `graph/` | **Compute graph core** — IR, builder, scheduler, backends, reuse cache (see §4 table) |
| `gguf.rs` | GGUF v3 parser (metadata KV + tensor table + data blob), multi-part (split) support, `ggml_pad` alignment |
| `block.rs` | 20+ quantized block types as `repr(C)` structs + fp16 conversions, matching `ggml-common.h` |
| `quants.rs` + `src/quants/*.rs` | AVX2+FMA / NEON+SDOT dot-product kernels (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/K-quants × Q8_0/Q8_K) + f32→Q8_0/Q8_K quantization, scalar fallback. The module file is the decider; the parts are `src/quants/{dot_q4_0,dot_q4_1,dot_q5,dot_q8_0,kquant,quantize_q8_0,quantize_q8_k,avx2,neon}.rs` ([#264](https://github.com/yusiwen/minfer/issues/264), [the source layout plan](./SOURCE-LAYOUT-PLAN.md)) |
| `kernel.rs` + `src/kernel/*.rs` | Quantized matmul dispatch (Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K/Q8_0) over activations, CPU scalar fallback, the shared worker pool, and the shared `embed_tokens` row getter |
| `vec_ops.rs` + `src/vec_ops/*.rs` | SIMD vector ops: RMSNorm, RoPE (Qwen2/Llama styles), softmax, SiLU, add/scale/mul, plus the f16/bf16 weight-row dots |
| `tensor.rs` | 4D `Tensor` (type/shape/strides/`Vec<u8>` data), ggml-compatible strides & byte sizing |
| `sampler.rs` | Repeat/frequency/presence penalties → top-k → top-p → temperature, seeded `StdRng` |
| `tokenizer.rs` | Self-contained BPE tokenizer, loaded from GGUF metadata (no tiktoken) |
| `template.rs` | GGUF `chat_template` rendering via minijinja + a Python-`str`-method hook (F7/#50), so Qwen3's think-block template renders; a template that cannot be rendered is a **loud refusal**, never a silent ChatML fallback (`docs/CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md`) |
| `models/` | Architecture implementations. `mod.rs` has the `ModelDef` trait + factory dispatch |
| `models/qwen2/` | Qwen2/Qwen2.5: `mod.rs` (model struct + trait impl), `graph.rs` (`Qwen2Graph::build`/`forward`), `loader.rs` (GGUF weights + hparams) |
| `models/qwen3/` | Qwen3 (dense): same triple — decoupled head dim + per-head Q/K norm (`qk_norm`); its ChatML+`<think>` template renders since F7 |
| `conversation.rs` | Multi-turn session state (append-only KV) behind `--cnv` |
| `server/` | OpenAI-compatible HTTP server (`serve`): axum + tokio, multi-slot, `/v1/chat/completions` streaming; `viz.rs` serves the viz page |
| `src/metal/` + `src/metal/kernels/*.metal` | Apple MPS (Metal) backend: L1 runtime (`MpsState`/`MetalDevice`), L2 command-buffer encoding, L3 shaders (the legacy whole-layer `layer_gpu` is retained for tests). The split into `src/metal/{runtime,encode,ops,policy}.rs` + `src/metal/kernels/` is [the source layout plan](./SOURCE-LAYOUT-PLAN.md) ([#265](https://github.com/yusiwen/minfer/issues/265)) |
| `cuda.rs` + `src/cuda/kernels/*.cu` | NVIDIA CUDA device layer + launch layer + kernels (feature-gated `--features cuda`); executed through the graph via `graph/cuda_backend.rs`. The split is [the source layout plan](./SOURCE-LAYOUT-PLAN.md) ([#262](https://github.com/yusiwen/minfer/issues/262), [#263](https://github.com/yusiwen/minfer/issues/263)) |
| `device_tier.rs` | cc-keyed device tier table + selector (measured GB10 row, llama.cpp-adopted consumer rows, GENERIC fallback); resolved once at init, feeds the MMQ gate, smem feasibility and plane-VRAM budget checks (docs 105–106) |
| `download/` | Hugging Face Hub + Ollama download, cached-name resolution, resume support |
| `dump.rs` | Per-layer hidden-state debug dump (gated by `--features debug_dump`) |
| `crates/minfer-cli/src/bench.rs` / `live.rs` / `trace.rs` / `crates/minfer-cli/src/spec_verify.rs` | llama-bench-style bench, live viz inference host, per-node trace export (`MINFER_TRACE`), D5 verify-step gate bench |

### The backend layers — runtime, launch, kernels, executors

Each device backend is split into four layers: runtime, launch/dispatch, kernel
sources, and graph executor. **Only the last layer is polymorphic.**

| layer | CUDA | Metal | CPU |
|---|---|---|---|
| L1 device/runtime | `src/cuda/methods/{init,weights,stream,buffers,copy,events,capture}.rs` | `src/metal/runtime.rs` | — (std threads) |
| L2 launch/dispatch | `src/cuda/methods/<family>.rs` + the `extern "C"` declarations each family owns (under `src/cuda/methods.rs`) | `src/metal/encode.rs` + `ops.rs` | `src/kernel/*.rs` |
| L3 kernel sources | `src/cuda/kernels/*.cu` + `common.cuh` | `src/metal/kernels/*.metal` | `src/quants/*.rs`, `src/vec_ops/*.rs` |
| L4 graph executor | `src/graph/cuda_backend.rs` | `src/graph/metal_backend.rs` | `src/graph/cpu_backend.rs` |

The CUDA paths in the table are already in place
([#262](https://github.com/yusiwen/minfer/issues/262),
[#263](https://github.com/yusiwen/minfer/issues/263)). The Metal paths landed with
Step 4 ([#265](https://github.com/yusiwen/minfer/issues/265), Mac-local,
2026-10-05); [SOURCE-LAYOUT-PLAN.md](./SOURCE-LAYOUT-PLAN.md) §8 has the
file-by-file tree, and each step updates this table when it lands.

Two rules explain why the crate uses **one flat interface** instead of a
directory per layer:

1. **Device is the first axis, the layer is the second.** Code is grouped by
   device before it is grouped by layer. `Backend` (in
   `src/graph/backend.rs`) and `registry.rs` are the one device seam:
   llama.cpp keeps `ggml-backend*.cpp/h` flat beside its per-device directories
   for the same reason. The launch layer cannot be separated from the runtime
   layer: the CUDA launchers are methods on `CudaState`, and the Metal launchers
   are methods on `MpsCommandBuffer`. Splitting them out would be a type
   refactor, not a file move.
2. **A `common` needs a second real implementation.** A shared abstraction is
   added only when at least two backends implement it *and* at least two
   callers use it with the same semantics. The one candidate today is
   `allocplan::DeviceMemory` (CUDA implements it; the Metal half is
   [#53](https://github.com/yusiwen/minfer/issues/53)). CPU's
   `quants.rs`/`vec_ops.rs` are deliberately **not** a device-private layer:
   they are the crate's numeric kernel library, used by `graph/kvformat.rs` and
   `graph/cuda_backend.rs`.

### src/graph/ — the compute graph core

| File | Role |
|------|------|
| `mod.rs` | `ComputeGraph` (topo-validated node list + inputs/outputs), `CNode`, `DType`, `BufRef`; re-exports the `Backend` **handle** from `registry.rs` |
| `registry.rs` | The backend **registry** (F4): the fixed id space (`Backend::CPU`/`METAL`/`CUDA`), the name surface and its three startup refusals, each entry's priority + capability record + pool/host-I/O hooks, and the `--backend` / `MINFER_BACKENDS` filter. Contract: `docs/BACKEND-REGISTRY-DESIGN.md` |
| `ops.rs` | `Op` enum (full payload `PartialEq`), `NodeMeta`, `AttnMode`, `FusedOp` |
| `builder.rs` | `GraphBuilder` — declarative construction (embedding/rms_norm/matmul/rope/attn/kvcache/…) |
| `alloc.rs` | Per-backend liveness allocator + persistent per-layer KV regions + `KvProvider` |
| `backend.rs` | `Backend` trait + `KvProvider` |
| `cpu_backend.rs` | CPU execution (wraps kernel.rs + vec_ops.rs) |
| `metal_backend.rs` | Metal execution (per-op MPS kernels; `cfg(target_os = "macos")`) |
| `cuda_backend.rs` | CUDA execution (feature-gated): int8 MMQ prefill + MMVQ decode (default-on), split-KV attention, CUDA Graph capture/replay |
| `scheduler.rs` | assign → split → execute (+ cross-backend copies at split boundaries) |
| `fusion.rs` | Pattern-matching fusion (`SwiGLU`; since #1189 the CUDA-only decode `Add → RmsNorm` rewrite), gated by backend `supports_fused` |
| `cache.rs` | `GraphCache` — params-only deterministic graph reuse |
| `params.rs` | `GraphParams`/`CParams`/`GraphType` — the reuse identity |
| `dot.rs` | Graphviz DOT export (`--dump-graph`) |
| `json.rs` | Graph JSON export for the viz page (`--dump-graph-json`, `MINFER_TRACE`) |

---

## 3. Inference Pipeline

The top-level flow lives in `crates/minfer-cli/src/main.rs`. A run does one
**prefill** pass and then an **autoregressive decode loop** (each new token
becomes the next input); both call `ModelDef::forward_graph_cached`, which goes
through the compute graph. Every forward pass follows the same sequence —
**build → assign → fuse → alloc → execute** — but the graph is cached per
`GraphParams` and reused. Only the first call with new parameters pays the
build, assign and allocate costs.

<figure class="book-figure">{{#include figures/06-inference-pipeline.svg}}</figure>

*Figure 6.1 - the whole run: resolve a model, load it, branch on mode, prefill once, then decode one token at a time, every forward running build, assign, fuse, alloc, execute through the graph the cache owns.*

**Generation parameters** (defaults match llama.cpp): `temp=0.8`, `top_k=40`,
`top_p=0.95`, `repeat_penalty=1.1` (last 64 tokens), `frequency_penalty=0.0`,
`presence_penalty=0.0`, `seed=42`, `n_ctx=4096`, `n_predict=512`. Sampling
applies the repeat, frequency and presence penalties in one pass, then top-k,
top-p and temperature in that order.

Timing is dual-caliber: `Prefill:` is prompt tokens divided by prefill wall
time. `Generated:` is generated tokens divided by decode wall time; it measures
pure decode and matches llama-bench's "Generation" caliber. `Total:` is
blended.

---

## 4. Compute Graph Architecture

A forward pass goes through five stages: **build a `ComputeGraph` → assign
backends → fuse → allocate → execute**. Building the graph is pure: it has no
side effects. The graph is built once per distinct `GraphParams` and then
reused; decode steps reuse the same graph, and the model's forward goes through
`Qwen2Graph::forward_cached`.

### 4.1 The IR

The IR (intermediate representation) has three main pieces:

- `ComputeGraph` holds topologically ordered `nodes` (the builder appends
  sources before consumers), `inputs`, `outputs`, and a `uid` for
  CUDA-Graph-style reuse.
- `CNode` is one node: its operation (`op`), its `src` dependencies, its
  `out_shape` and `out_dtype`, its `backend` (None until assigned), and its
  `meta` (weight names and RoPE/attention parameters).
- `Op` carries the full payload (`RmsNorm{eps}`, `MatMul{transpose_b}`,
  `KvcacheStore{layer}`, …), so two graphs can be compared structurally.

### 4.2 Builder (`GraphBuilder`)

Per-architecture code calls methods on the `GraphBuilder`, mirroring
llama.cpp's `llm_graph_context`: `embedding`, `rms_norm`, `qk_norm` (Qwen3's
per-head Q/K norm), `matmul`, `get_rows`, `rope`, `silu`, `add`, `mul`,
`swiglu`, `softmax`, `attn`, `kvcache_store`/`kvcache_load`, and the
decode-fusion constructors `fused_qkv`/`qkv_bias_rope_store`/`fused_ffn`.
Building is pure: no computation happens at build time.

### 4.3 Scheduler pipeline

```
assign_backends → fuse → alloc_graph → execute
```

1. **assign_backends.** Each node gets the highest-priority backend whose
   `supports_op` returns true (Metal → CUDA → CPU). Weight registration decides
   whether the GPU can run it.
2. **fuse.** Pattern matching rewrites `Mul(Silu(X),Y) → SwiGLU`, and since
   #1189 also performs the CUDA-only decode rewrite `Add → RmsNorm` in place.
   Each backend enables a fusion through `supports_fused`, so hand-written
   kernels are not fused twice. The plan's second rule
   (`RoPE(Add(X,B)) → FusedBiasRope`) was **removed**: no backend ever claimed
   that capability, and the bias+rope work now ships as the builder's decode
   nodes (`FusedQKV`/`QkvBiasRopeStore`), whose `attn_bias_rope_store` kernel
   covers the bias+rope part. `BatchMatMul` stays deferred because the IR has
   a single output (`COMPUTE-GRAPH-DESIGN.md` §5.4).
3. **alloc_graph.** A per-backend liveness allocator shares buffers between
   nodes whose live ranges do not overlap. **Persistent per-layer KV regions**
   survive rebuilds. In-place ops alias their input buffer (see §4.5).
4. **execute.** The scheduler runs the graph in splits, where a split is a
   contiguous run of nodes on one backend. For each split it syncs the previous
   backend, copies the split's inputs across backends (`copy_across`, a host
   round trip through shared memory), runs the nodes, and syncs once more.
   Metal batches one `MpsCommandBuffer` per split and submits it at
   `synchronize()`.

### 4.4 Reuse (`GraphCache`)

**Params-only deterministic reuse** (llama.cpp's `allow_reuse` invariant) means
the graph topology depends only on its parameters. `GraphParams` holds
`n_tokens`, `n_out` (tail rows), `gtype`, `cparams` (`n_ctx`, `flash_attn`,
`gpu`, `fuse_qkv`, `fuse_ffn`, `explicit_span`) and `weights_version`. Equal
parameters produce an identical graph.

`n_past` is deliberately absent: it is execution data, not topology.
`CParams.gpu` records which backends participate, so a backend toggle forces a
rebuild. `GraphCache` owns the allocator, so KV regions survive rebuilds such as
the prefill→decode transition. `try_reuse` compares parameters only, and debug
builds assert structural consistency (`Op: PartialEq`).

### 4.5 Core invariants (must not be violated)

1. **KV positions are data, not structure.** `KvcacheStore/Load` carry only the
   layer index; write positions come from the `positions` input node. The
   topology never depends on `n_past`.
2. **Each layer owns TWO persistent KV regions (K and V)**, resolved by
   `kv_pair(layer)` (`KvProvider`). The store node's output buffer is the K
   region; backends write the V sibling via `kv_pair`.
3. **GGUF weight layout.** Metadata is `[in, out]` (`ne[0]` fastest), memory is
   `[out][in]` row-major, so matmul dimensions are `od = shape[1]` and
   `id = shape[0]`. Activations have shape metadata `[d, nt, 1, 1]` and
   token-major memory `[nt][d]`. I32 inputs are stored as `f32::from_bits` bit
   patterns (`fill_input_i32`).
4. **In-place ops (`Silu`, `RoPE`) alias their input buffer.** The allocator
   maps the output to the input's `BufRef` only when the input's sole consumer
   is this op and both are on the same backend. **Never host-copy a GPU-pending
   buffer:** a host `copy_in` of a producer that is encoded but not submitted
   reads stale data. This was the Phase-3 KV-corruption bug. Cross-backend
   in-place inputs get a fresh buffer, because the producer has completed
   before the split boundary, so the copy is safe there.
5. **Execution follows build order.** Build order is a valid topological order
   by construction. That guarantees a KV store runs before the attention that
   reads it. Nodes with no allocated buffer (dead nodes, such as fusion
   orphans) are skipped.
6. **CPU vs GPU activation paths differ numerically.** CPU matmuls are
   Q8_0×Q8_0, with activations quantized. GPU backends read f32 activations for
   all weight types, and CUDA prefill also offers a default-on int8 MMQ path.
   Compare each path against its own reference, not against the other.

### 4.6 Per-layer computation (Qwen2) — as built by `graph.rs`

<figure class="book-figure">{{#include figures/06-per-layer-forward.svg}}</figure>

*Figure 6.2 - one Qwen2 layer as the graph builder emits it: the attention block then the FFN block, with the two fusions and the persistent KV regions called out on the right.*

GQA (grouped-query attention) maps each query head `h` to KV head
`hk = h / gqa`. The KV head dimension is independent: `n_kv_embd` is read from
the K weight's `ne[1]`. That lets Qwen2.5-0.5B (`n_embd=896`, `n_head=14`,
`hd=64`, `n_kv_embd=128`) stride correctly.

### 4.7 Prefill vs decode

| Phase | `nt` (tokens) | Notes |
|---|---|---|
| **Prefill** | > 1 | graph type `Prefill`; KV store writes all positions, attention reads the full written prefix |
| **Decode** | 1 | graph type `Decode`; **same topology** as prefill modulo `nt` → the graph is rebuilt once (KV persists), then reused for every subsequent token |

Attention and the KV regions stay on the same backend by construction, so the
graph path needs no per-token KV drain.

---

## 5. Backend Layering

### 5.1 The `Backend` trait (`graph/backend.rs`)

The `Backend` value stored on a node in the IR is **not** the `Backend` trait below. Since F4 it
is a `Copy` handle, an id into `src/graph/registry.rs`; the trait is implemented by the backend
pools (CPU, Metal, CUDA) and held by the registry entry. The name, id, priority and capability
record live on the handle and its registry entry, not on the trait (`Backend::name()` is
`registry.rs:105`). This is the one place where the signatures are written down, so the
walkthroughs and design docs point here instead of copying them:

```rust
/// KV-region access: each layer owns two persistent regions (K and V).
pub trait KvProvider {
    fn kv_pair(&self, layer: usize) -> Option<(usize, usize)>;   // (k_buf_id, v_buf_id)
}

pub trait Backend: Send + Sync {
    fn supports_op(&self, op: &Op, dtype: DType) -> bool;
    fn supports_fused(&self, fused: &FusedOp) -> bool;
    fn supports_attn_span(&self) -> bool { false }       // E1: explicit attention windows (CPU/CUDA/Metal)
    fn weights_bytes(&self) -> usize { 0 }               // E4: bytes the memory budget is charged for
    fn alloc_buffer(&mut self, size: usize) -> usize;    // backend's own pool
    fn free_buffer(&mut self, id: usize);
    fn pool_len(&self) -> usize;
    fn alloc_fresh(&mut self, size: usize) -> usize;     // bypasses the recycle free list (split-boundary staging)
    fn execute_node(&mut self, node: &CNode, in_bufs: &[usize],
                    out_buf: usize, kv_pair: Option<(usize, usize)>) -> Result<(), String>;
    fn copy_cells(&mut self, dst: BufRef, src: BufRef, dst_row: usize, src_row: usize,
                  rows: usize, elems_per_cell: usize) -> Result<(), String>;   // C3 compaction / C2 shift
    fn read_host(&self, id: usize) -> Option<&[f32]>;
    fn write_host(&mut self, id: usize, data: &[f32]) -> Result<(), String>;
    fn write_host_window(&mut self, id: usize, offset: usize, data: &[f32]) -> Result<(), String>;
    fn synchronize(&mut self);
    fn retire(&mut self) { self.synchronize(); }         // release device objects for a dropped pool
    // CUDA only: try to replay a captured graph for (uid, range); capture is
    // gated to decode-shaped graphs. Default impl returns false.
    #[cfg(feature = "cuda")]
    fn graph_replay(&mut self, uid: u64, range: (usize, usize), nt_hint: Option<usize>) -> bool;
}
```

The KV pair is **not** on `Backend`. It belongs to the separate `KvProvider` trait above, which
the executor uses to resolve a layer's sibling region. The number of methods is deliberately not
written down here: a count in prose would be one more thing to keep true, and the sketch above is
the list.

- **CPU** (`cpu_backend.rs`): a `Vec<f32>` pool. It executes through
  `kernel.rs` + `vec_ops.rs`. F32 weights use a plain f32 matmul; quantized
  weights use `cpu_quant_matmul_f32`, the Q8_0-activation path.
- **Metal** (`metal_backend.rs`, macOS): a shared-memory `MTLBuffer` pool. It
  dispatches each op to `MpsState`'s kernels (rms_norm,
  quant_matmul_f32_on_gpu_buf, rope, silu, add, mul, swiglu, embed_tokens_gpu,
  store_kv, gqa_attn_f32), with one command buffer per split. Weights are
  resolved by name from `MpsState`'s registry
  (`weight_buf(name) -> (buffer, offset)`).
- **CUDA** (`cuda_backend.rs`, feature-gated `--features cuda`): wraps the
  `cuda.rs` device layer. It dispatches each op with int8 MMQ prefill and MMVQ
  decode (both default-on; `MINFER_MMQ=0` reverts; the MMQ gate resolves from
  the `device_tier.rs` device-tier table), split-KV attention, and CUDA Graph
  capture/replay keyed on the graph `uid` (`graph_replay`, decode-shaped only).
  Implementation record: `docs/CUDA-BACKEND-DESIGN.md`; per-step optimization
  history: `docs/CUDA_OPTIMIZATION.md`.

The **allocator owns every backend pool** (the single source of truth). The
scheduler handles assignment, cross-backend copies and synchronization.

### 5.2 Selection rules

Assignment asks the registry for the first backend in **priority** order — Metal 300, CUDA 200,
CPU 100 (`src/graph/registry.rs:72-75`) — that has a pool, is not fenced off, and reports the op as
supported. CPU is tried last and is always allowed, so every op gets an answer
(`GraphAllocator::supports_for`, `src/graph/alloc.rs:403`). The fence is `--backend <name>` or
`MINFER_BACKENDS=<csv>`. An unknown name, a name this build does not contain, and a name this
machine cannot use are three separate startup refusals. The two orders (identity and priority),
the name surface (the accepted names) and those refusals are the contract in
`docs/BACKEND-REGISTRY-DESIGN.md`; the user-facing flags are in `docs/USAGE.md`.

- **Metal.** All graph weights must be registered on the GPU
  (`Qwen2Graph::weights_on_gpu` mirrors the old per-layer check).
  `MINFER_DISABLE_MPS=1` forces the CPU.
- **CUDA.** Feature-gated (`--features cuda`); every graph weight must be
  registered on the GPU and a device must be present. A node whose block the E5
  offload plan left on the CPU never reaches the device: `supports_for` answers
  `CPU` for it, so a partially offloaded model cannot run a block whose weights
  were never registered there. `MINFER_DISABLE_CUDA=1` is presence-checked and
  forces the CPU.
- **CPU.** Always available. On x86 it dispatches AVX2 through
  `is_x86_feature_detected!("avx2")`; on aarch64 it uses NEON+SDOT; other CPUs
  use the scalar path. `MINFER_NO_NEON=1` forces scalar. Since
  [#56](https://github.com/yusiwen/minfer/issues/56), the K-quant dots also
  have an AVX-512/VNNI path, gated by `MINFER_NO_AVX512=1` and
  `MINFER_NO_AVX2=1`.

### 5.3 GPU safety

Every Metal submit waits with a 10 s bound and checks its status. No path may
return early past a `threadgroup_barrier`; device limits are queried at runtime,
never hardcoded; and guard failures call `gpu_abort` with the actual values. In
the graph architecture, **kernel-invariant violations return `Err` from
`execute_node` and must NOT be treated as a silent CPU fallback**. Backend
assignment at build time decides where operations run; only genuine support
limitations, such as raw weights, select the CPU backend. See
[GPU_SAFETY.md](./GPU_SAFETY.md).

---

## 6. Quantization & Tensor Layout

- **Weight layout** (`block.rs`): `repr(C)` blocks that match
  `ggml-common.h`. Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 use 32-value blocks;
  Q4_K/Q5_K/Q6_K use 256-value super-blocks. Supported: Q4_0, Q4_1, Q8_0,
  Q4_K, Q6_K, Q5_0, Q5_1, Q5_K (CPU, CUDA and Metal), and F32/F16 norms and
  biases.
- **Activation quantization**: CPU matmuls quantize f32 activations to Q8_0
  as they run (`quants.rs`); Metal reads f32 directly.
- **GGUF parsing** (`gguf.rs`): data is aligned with
  `ggml_pad(x, n) = (x + n - 1) & !(n - 1)`; tensor strides are computed from
  each type's block size exactly as ggml does; and split multi-part models are
  merged into one tensor index.

<figure class="book-figure">{{#include figures/06-gguf-parsing.svg}}</figure>

*Figure 6.3 - a GGUF file is two halves: metadata becomes hparams, tokenizer and chat template, while the tensor table plus the data blob becomes typed tensors.*

---

## 7. KV Cache

The graph path owns the KV cache. It has **two persistent regions per layer (K
and V)**, each sized `n_kv_embd × n_ctx` and allocated in the backend pool the
layer runs on. `kv_pair(layer)` resolves them; the KV store node writes K and V
at the positions carried by the `positions` input, and attention reads the
written prefix. The regions live inside the `GraphCache`'s allocator and
**survive graph rebuilds** (the prefill→decode transition).
`MINFER_CACHE_TYPE=f16` selects an f16 GPU cache where the kernels support it.

The pre-graph `cache.rs` `KVCache` type, and the unused `&mut KVCache` argument
on `ModelDef::forward`, were deleted in
[#252](https://github.com/yusiwen/minfer/issues/252). These regions are now the
only KV store.

---

## 8. Adding a New Architecture

1. Create `src/models/<name>/` with `mod.rs`, `graph.rs` and `loader.rs`.
2. Add a `match` branch in `src/models/mod.rs::load_model()` for the new
   `general.architecture` value.
3. In `loader.rs`, define `HParams` (including `n_kv_embd`) and `LayerWeights`
   and parse them from GGUF metadata. Both `qwen2.*` and `llama.*` prefixes are
   accepted.
4. In `graph.rs`, implement
   `build_graph(&self, params: &GraphParams) -> ComputeGraph`. It must be
   deterministic in `params` (the reuse invariant) and use `GraphBuilder`,
   mirroring llama.cpp's `llm_graph_context` builder methods.
5. In `mod.rs`, implement `ModelDef` (`forward`, `build_graph`, `forward_graph`,
   `forward_graph_cached`, `as_any`, `special_tokens`,
   `n_layer`/`n_head_kv`/`n_embd_head`/`n_kv_embd`/`n_vocab`, `rope_style`).
   `models/qwen3/` is the worked example of a second architecture (decoupled
   head dim and per-head Q/K norm).
6. If needed, add a chat template format in `template.rs`.

Architectures that share Qwen2's tensor naming convention (LLaMA, Mistral,
Phi) are the easiest ports. The `RopeStyle` enum defines both Qwen2
(non-interleaved) and Llama (interleaved) pairings. The **loader reads the
architecture** to pick one
([#723](https://github.com/yusiwen/minfer/issues/723)), so a Llama file is not
hard-coded to Qwen's layout. All three backends serve both layouts: CUDA used
to refuse the interleaved one, and
[#735](https://github.com/yusiwen/minfer/issues/735) added
`rope_f32_interleaved`, a separate kernel so the NEOX path stays bit-identical
to the fused epilogue. A family that needs a third layout still requires a
loader change plus backend kernels. See `docs/MODEL-SUPPORT-ROADMAP.md`,
"Cost model: what a port actually costs".

---

## 9. Model Download

`crates/minfer-cli/src/download/mod.rs` resolves `hf:<repo>[:<quant>]` and
`ollama:<model>[:<tag>]` URIs. It downloads through curl, supports size-checked
resume and matches quantizations to single or split files case-insensitively.
Models are stored under `~/.cache/minfer/models`, and a cached filename can be
passed directly as the model argument.

---

## 10. Related Documentation

| Topic | Location |
|---|---|
| Compute graph design + rewrite plan + implementation record (per-phase commits) | `docs/COMPUTE-GRAPH-DESIGN.md` |
| llama.cpp compute-graph design analysis (ggml_cgraph / scheduler / reuse) | `docs/LLAMA-COMPUTE-GRAPH.md` |
| Metal backend optimizations / gap analysis (primary tracking) | `docs/METAL_OPTIMIZATIONS.md` |
| GPU safety conventions + audit | `docs/GPU_SAFETY.md` |
| CPU backend optimizations | `docs/CPU_OPTIMIZATIONS.md` |
| CUDA optimization history + per-step records | `docs/CUDA_OPTIMIZATION.md` (+ `docs/cuda_optimization_steps/`) |
| Debug dump format | `docs/debug-dump.md` |
| Historical bugs / debugging notes | `docs/BUG-6-KV-CACHE-INDEXING.md`, `docs/QWEN2.5-*`, `docs/DEBUGGING-*` |

---

# Appendix A — Legacy Imperative Architecture (removed in Phase 6)

> Historical reference. The imperative per-layer forward
> (`models/qwen2/forward.rs`) was the engine's core until the compute graph
> replaced it (Phase 6). It is preserved here in the same structure so old
> notes, benchmarks and kernel analyses remain interpretable. **Do not treat
> this as the current design.**

## A.1 Design stance (then)

The engine ran a direct per-layer forward loop instead of a compute graph:
"simpler, easier to trace, and the whole layer can be fused onto the GPU." The
GPU fallback was per-layer and safe: a layer that could not run on the GPU (for
example, because its weight type was unsupported) submitted partial GPU work,
downloaded the hidden state, and continued on the CPU.

## A.2 The old forward pass

`ModelDef::forward(tokens, positions, kv)` was implemented in
`models/qwen2/forward.rs` as an imperative loop:

<figure class="book-figure">{{#include figures/06-old-imperative-forward.svg}}</figure>

*Figure 6.4 - the deleted imperative loop: the same math, but the decode-time fusions lived in hand-written kernels instead of builder nodes.*

At decode time, the old code fused QKV (`nt==1`) through a concatenated
`blk.{il}.attn_qkv` weight, fused bias+RoPE+store (`attn_bias_rope_store`) and
used a fused SwiGLU kernel. The last layer computed only the tail `n_out` rows,
an `inp_out_ids`-style partial-row optimization. That tail-row optimization
**was later carried into the graph path** as G3: the builder inserts
`GetRows(wo, tail_ids)` (and the same for the residual) before the last layer's
FFN, so the last FFN, final norm and `lm_head` all run on only `n_out` rows
(`models/qwen2/graph.rs:77`, `:287-290`; `GraphParams.n_out` is part of the
reuse identity).

## A.3 Old backend layering & fallback

<figure class="book-figure">{{#include figures/06-old-backend-layering.svg}}</figure>

*Figure 6.5 - the deleted fallback: the device decision was made once for the embedding and then re-made per layer, and the first ineligible layer handed the rest to the CPU.*

Selection rules at the time:

- **Metal**: layer 0 had to have all 7 weight matrices and norms registered on
  the GPU. Within a layer, all 7 matrices had to be **all Q4 group**
  (Q4_0/Q4_1) or **all QK group** (Q4_K/Q5_0/Q6_K); Q5_1/Q5_K used the f32 path
  and were exempt. `MINFER_DISABLE_MPS=1` forced the CPU.
- **CUDA** (`--features cuda`): every layer's 7 matrices had to be either
  Q4_0/Q4_1 or Q4_K/Q6_K. Decode replayed a captured CUDA Graph.
- **CPU**: always available. AVX2 dispatch went through
  `is_x86_feature_detected!("avx2")`, with a scalar fallback elsewhere and the
  AVX-512/VNNI K-quant dots
  ([#56](https://github.com/yusiwen/minfer/issues/56)).

The GPU path had no per-token CPU→GPU KV drain
(`sync_kv_to_cpu`). GPU-layer failure is deterministic by weight type, so the
sync only ran in the fallback branch.

## A.4 Old KV cache

`cache.rs` provided a per-layer cache that did not depend on the model
architecture. `k` and `v` were pre-allocated `Vec<f32>` of `max_size × dim`, and
`size` tracked the current sequence length. `store_multi` wrote K and V for
many positions at once during prefill; decode wrote one. The GPU kept its own
buffers and `sync_kv_to_cpu` copied them back only on the CPU-fallback path.
`MINFER_CACHE_TYPE=f16` selected an f16 GPU cache as an opt-in.

## A.5 Old "Adding a New Architecture"

1. Create `src/models/<name>/` with `mod.rs`, `forward.rs`, `loader.rs`.
2. Add a `match` branch in `src/models/mod.rs::load_model()`.
3. Define `HParams` (including `n_kv_embd`) and `LayerWeights` in `loader.rs`.
4. Implement the per-layer forward pass in `forward.rs` using `kernel::`,
   `vec_ops::`, `cache::`.
5. Implement `ModelDef` in `mod.rs`.
6. Add a chat template format in `template.rs` if needed.

## Decisions governing this document

This page is the *current contract*. The decisions behind it are frozen as
Architecture Decision Records (ADRs):
- [ADR-0001](adr/0001-inference-runs-through-one-declarative-compute-graph.md) — Inference runs through one declarative compute graph
- [ADR-0012](adr/0012-device-first-layering-and-no-premature-common.md) — Device is the first axis, the layer the second — and no premature `common`
- [ADR-0002](adr/0002-topology-is-a-function-of-graph-params.md) — Topology is a function of `GraphParams` alone, so `positions` cannot be structure
- [ADR-0007](adr/0007-no-ml-frameworks-every-operator-is-hand-written.md) — No ML frameworks: every operator is hand-written
- [ADR-0076](adr/0076-a-tensor-s-bytes-are-a-mapping-handle-plus-a-range.md) — A tensor's bytes are a mapping handle plus a range, never a `'static` view of a mapping (supersedes ADR-0075)
- [ADR-0077](adr/0077-a-metal-registration-is-released-with-its-model.md) — A Metal registration is released with its model, and the cache belongs to the engine
- [ADR-0078](adr/0078-a-cuda-weight-is-released-with-its-model-and-a-capture-holds-a-lease.md) — A CUDA weight is released with its model, and a live captured graph holds a lease
- [ADR-0008](adr/0008-gpu-safety-bounded-waits-and-runtime-limits.md) — GPU safety: bounded waits, no early return past a barrier, runtime device limits
- [ADR-0009](adr/0009-a-failure-is-an-error-never-a-silent-fallback.md) — A failure is an error, never a silent fallback
- [ADR-0013](adr/0013-cpu-quantizes-activations-device-reads-f32.md) — The CPU quantizes activations to Q8_0; a device reads f32
