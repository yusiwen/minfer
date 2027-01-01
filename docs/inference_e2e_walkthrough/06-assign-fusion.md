# 06 · Assign + fusion — every node picks an engine, then patterns fold

> **Stage**: [05 — Graph build: the IR and the builder](05-graph-builder-ir.md) → **assign
> backends + fuse op patterns** → [07 — Memory allocation: liveness and the KV regions](07-allocator-liveness-kv.md)
> (row 6 of the index master table: the graph leaves its "pure IR" form here and becomes
> executable, but nothing has been allocated or run yet).
> **Code**: `src/graph/scheduler.rs::assign_backends` (line 74) · `src/graph/alloc.rs::supports`
> (line 384) · `src/graph/backend.rs` (the `Backend` trait) ·
> `cpu_backend.rs` / `metal_backend.rs` / `cuda_backend.rs` (`supports_op`, `supports_fused`) ·
> `src/graph/fusion.rs::run` (line 30) · call site `src/models/qwen2/graph.rs::forward_cached`
> (line 469, mirrored in `qwen3/graph.rs`) · `src/graph/params.rs` (`CParams`).
> Lines verified at `9cf8a0d77078b5693692ace24bf20911425988d8` (2027-01-01).

## 1. Background — where this stage sits

Doc 05 left us with a `ComputeGraph`: a plain data structure that lists every math operation of
the transformer as a node, with edges pointing from each node to the nodes that produce its
inputs. Nothing has been computed; nothing has been allocated; the graph is a *description*, not
a program. In compiler language this description is called an **IR (intermediate
representation)**: a neutral, engine-independent way of writing down "what should be computed",
so that several different engines can later agree on how to compute it.

This stage performs the two transformations that turn that description into something an
engine can actually run:

1. **Backend assignment.** Every node gets a **backend** — one of the engine implementations
   that can execute a node: `CPU`, `Metal` (macOS GPU), or `Cuda` (`--features cuda`, NVIDIA
   GPU). A backend is more than a pile of math code. It owns its own **buffer pool** (its own
   memory for intermediate results), its own **kernels** (the small, hand-tuned functions that
   actually crunch numbers — a matmul kernel, a rotary position embedding (RoPE) kernel, …),
   and the machinery to schedule that work on its device. Assignment answers one question per
   node: *who computes this?*
2. **Fusion.** A **rewrite pass** walks the graph and looks for small, fixed *patterns* of nodes
   that some backend knows how to compute in a single kernel — a **fused op**. When both the
   pattern matches *and* the node's assigned backend says "I have a kernel for that", the pass
   replaces the pattern with one fused node. This stage ships one pattern: `Mul(Silu(x), y)`
   folds into a single `SwiGLU` node. (The plan's second pattern, `RoPE(Add(x, b))` →
   `FusedBiasRope`, was removed once it became clear no backend would claim the capability —
   the bias+rope work ships as the builder-built decode nodes; see §2.3.)

Both transformations happen **once per graph build**, not once per token. The engine builds the
graph on the first forward (and on any rebuild), runs assign → fusion immediately after, and
then stores the finished graph in the `GraphCache`. Every decode step afterwards reuses that
exact graph and only refreshes its input *data* (doc 13). So the cost of assignment and fusion
is paid a handful of times per run, while their benefit — cheaper execution — is paid off on
every single forward.

Why does this stage exist at all? Two reasons, one per transformation.

*Without backend assignment*, the engine would have to pick an engine *while running* — and the
tempting version of that ("this kernel failed on the GPU, let's quietly redo it on the CPU") is
exactly what minfer forbids. Silent mid-run fallback makes results backend-dependent in
surprising ways, hides kernel bugs, and makes execution non-deterministic. minfer's convention
(documented in `docs/GPU_SAFETY.md`) is the opposite: the decision is made once, at build time,
and if a kernel invariant is violated at run time the run **aborts with an error** rather than
falling back.

*Without fusion*, the graph would execute every tiny operation as its own kernel launch. Each
launch has a fixed cost (on a GPU it means encoding and submitting work; on the CPU it means a
thread-pool dispatch), and each intermediate result is written to memory and read back. Elementwise
ops like SiLU and Mul are dominated by exactly those memory round trips — the arithmetic itself
is trivial. Fusing the two-launch, three-memory-trip pattern into one kernel removes a full
write + read of the intermediate buffer and one launch, per layer, per forward. §2.3 does that
arithmetic with real byte counts.

One piece of vocabulary before we dive in: a **dispatch** (or **launch**) is the act of handing
one kernel invocation to an engine. On the CPU, that means waking the thread pool for one
operation; on Metal, it means recording the kernel into a **command buffer** (a batched to-do
list for the GPU; doc 08 covers submission). Dispatches are individually cheap but never free,
and decode (one token per forward) multiplies their cost by every layer of the model.

## 2. Principle — how it works and why

### 2.1 Capability-driven assignment: ask each engine, in priority order

The policy that assigns backends is one line long (we'll read it in §3.2):

> for every unassigned node: the first backend — trying **Metal, then CUDA, then CPU** — whose
> `supports_op(op, dtype)` answers "yes" gets the node; if nobody answers, the node goes to CPU.

`supports_op` is a **capability query**: a pure yes/no function from `(operation, data type)` to
`bool`, implemented *by each backend about itself*. The scheduler never consults a master table
of "which ops run where"; it just asks the engines in order. The **priority order is a number in
the registry** (`src/graph/registry.rs:`: Metal 300, CUDA 200, CPU 100), which the allocator
walks through `supports_for` (`src/graph/alloc.rs:403`); the `supports` helper beside it is
`#[cfg(test)]` since F4. Metal is asked first because, when available, it is the fastest engine;
CUDA second; CPU last, and CPU is also the landing pad
(`or(Some(CPU))`) when nothing else is enabled.

`dtype` (**data type**) matters here: nodes carry `out_dtype` (f32 for activations; i32 inputs
are stored as f32 bit patterns — a doc 05 fact). A backend that only has f32 kernels answers
"no" for anything else, and the query result reflects what that backend can *actually* execute,
not what would be nice to execute.

Two facts make GPU assignment possible at all, and both are decided before this stage runs:

- **Weights must already live on the GPU.** A matmul node assigned to Metal is useless if the
  weight tensor it needs is only on the host. The model layer therefore gates GPU participation
  all-or-nothing: `metal_on = metal_available() && Self::weights_on_gpu(model)` — either every
  matmul weight is registered on the GPU registry, or the whole graph stays on CPU
  (`src/models/qwen2/graph.rs:`; the CUDA arm is the same shape at line 435). This is why
  doc 03 (weight registration) is a *precondition* of this stage.
- **The user can opt out.** `MINFER_DISABLE_MPS=1` makes `metal_available()` false
  (`src/metal/runtime.rs`), so the priority question falls straight through to CPU.

And one design rule makes the assignment trustworthy: **it is a build-time decision, full stop.**
Three concrete consequences, all visible in the code:

1. **No mid-run fallback, ever.** Once a node is assigned, its buffer lives in that backend's
   pool and its kernel is that backend's kernel. If a kernel invariant is violated at execution
   (a shape mismatch, an unregistered weight, a device-limit problem), `execute_node` returns
   `Err` and the run aborts — `docs/GPU_SAFETY.md` rule 1: *"Kernel-invariant violations return
   `Err` from `execute_node` — never a silent CPU fallback."* The CPU backend even has an
   explicit arm that turns "I have no kernel for this fused op" into a loud error
   (`cpu_backend.rs:`, quoted in §3.4). A quiet fallback would mask the bug the guard
   exists to catch.
2. **Splits are deterministic.** The scheduler partitions the graph into *splits* — maximal
   runs of consecutive nodes on the same backend (doc 08) — and copies data across backends only
   at split boundaries. Because every node's backend is fixed before execution, the split map
   and the copy set are pure functions of the graph. Nothing about them can wobble run to run.
3. **Participation is recorded in the reuse identity.** `CParams.gpu` stores "did a GPU take
   part in this graph?" Because graph reuse is params-only (equal `GraphParams` ⇒ rebuild
   skipped), the flag makes a backend toggle — MPS becoming available mid-session, or the env
   var flipping between runs — *force a rebuild* instead of silently reusing a graph whose
   backends are wrong. The comment on the field says exactly this
   (`params.rs:`, quoted in §3.2).

### 2.2 What fusion is, and why elementwise fusion is a bandwidth story

**Fusion** means replacing a fixed pattern of small operations with one operation that computes
the same result. The pattern this stage actually folds today is the feed-forward network (FFN)
activation of every Qwen2/Qwen3 layer:

```
gate = matmul(normed, W_gate)        # [nt, nf]
up   = matmul(normed, W_up)          # [nt, nf]
g    = silu(gate)                    # [nt, nf]   SiLU(x) = x · sigmoid(x)
sw   = g * up                        # [nt, nf]   (Op::Mul)
out  = matmul(sw, W_down)            # [nt, d]
```

The `silu`-then-`mul` pair is the pattern `Mul(Silu(x), y)`; the fused form is one node
`Op::SwiGLU(gate, up)` — the same acronym the model cards use for this activation
(*Swi**GLU*** = SiLU-gated GLU).

Why is this worth a pass? Look at what the two kernels do to memory. Call `A` the size of one
intermediate buffer, `A = nt · nf · 4` bytes in f32. Elementwise kernels read their inputs and
write their output in full; they do ~one multiply per 4 bytes moved. That ratio (work per byte)
is called **arithmetic intensity**, and it is so low that the *memory traffic* — not the math —
sets the runtime. This is what "**bandwidth-bound**" means: you could make the arithmetic ten
times faster and barely notice.

Count the traffic of the unfused pair, per layer, per forward:

| kernel | reads | writes |
|---|---|---|
| `silu` | gate: `A` | silu-out: `A` |
| `mul` | silu-out: `A`, up: `A` | out: `A` |
| **total** | **3A** | **2A** |

The fused `swiglu` kernel reads gate + up and writes out once:

| kernel | reads | writes |
|---|---|---|
| `swiglu` | `2A` | `A` |
| **total** | **2A** | **A** |

Fusion removes **one full write plus one full read of the intermediate buffer = 2A bytes per
layer**, and one dispatch. Now put real numbers on it (Qwen2.5-0.5B: hidden 896, intermediate
`nf = 4864`, 24 layers):

- **Prefill** (say a 512-token prompt, `nt = 512`): `A = 512 × 4864 × 4 B ≈ 9.96 MB`, so 2A ≈
  **19.9 MB saved per layer → ≈ 478 MB of memory traffic avoided in one prefill**, plus 24
  fewer dispatches. On a GPU moving tens of GB/s for scattered elementwise work, that is real
  time.
- **Decode** (`nt = 1`): `A = 19.4 KB`, so 2A ≈ 39 KB per layer → under 1 MB across the model —
  *bandwidth is irrelevant here*. The decode win is the **dispatch**: every Metal pass costs a
  host-side encode (`MINFER_OP_PROFILE=1` prints this cost per op; metal_backend.rs:),
  and at one token per forward there is nothing else to hide it behind.

That decode asymmetry is why minfer has *two* fusion mechanisms, and keeping them apart is the
clearest way to understand this stage:

- **The FusionPass** (this doc) folds *general* patterns — the SwiGLU pair on **any** graph,
  prefill or decode, CPU or GPU, and (#1189) a CUDA-only decode residual boundary: `Add -> RmsNorm`
  becomes the two-input `Op::RmsNorm` in place. It is small, safe, and always runs.
- **The builder's decode fusions** (doc 05 introduced them; this doc explains the division of
  labor) go much further but only for `nt == 1` on GPU: `Op::FusedQKV` replaces 3 matmul + 3
  bias + 2 rope + 2 key-value (KV) store dispatches with 2 dispatches (**10 → 2**, measured
  ~+11% decode throughput on 0.5B), and `Op::FusedFFN` replaces 2 matmul + silu + mul with 2
  dispatches (**4 → 2**, ~+3%; `docs/COMPUTE-GRAPH-DESIGN.md` §17 rows G4/G5). Those are
  *built* as single nodes because they need special kernels with unusual shapes (a concat
  weight `blk.{i}.attn_qkv`, an in-place offset swiglu), not because a pattern matcher found
  them.

### 2.3 The rewrite, node by node

The SwiGLU rewrite on one FFN fragment. Note what the pass does *not* do: it does not delete the
old `silu` node — it merely stops referencing it. The node becomes an **orphan** (no consumers),
and the *next* stage (the allocator, doc 07) gives orphans no buffer, so the executor skips them
(§3.4). The pass itself stays a pure op-substitution:

<figure class="book-figure">{{#include ../figures/20-ffn-fusion.svg}}</figure>

*Figure 20.1 - the SwiGLU rewrite: the two matmuls meet in one node, the Silu node is left orphaned, and one [nt, nf] buffer stops being written.*

The matcher's exact logic (`fusion.rs:`, read in full in §3.2):

1. Find a node whose op is `Op::Mul` with exactly two sources.
2. Check whether either source is an `Op::Silu` (the pattern may arrive as `Mul(Silu(x), y)` or
   `Mul(y, Silu(x))` — both are handled; the *other* operand becomes `up`).
3. Ask the **assigned backend of the Mul node**: `supports_fused(FusedOp::SwiGLU)?`
4. If yes: rewrite the Mul node in place — op becomes `Op::SwiGLU`, sources become
   `[gate, up]`. Shapes are unchanged (`SwiGLU`'s output shape equals the Mul's), so nothing
   downstream moves.

The plan's second pattern, `RoPE(Add(x, b), pos)` → `Op::FusedBiasRope(base, bias, pos)`, is
**gone**. It was implemented and gated on `supports_fused(FusedOp::BiasRope)`, but no backend ever
claimed that capability (CPU and Metal list only `SwiGLU`; CUDA lists `SwiGLU` and, since #1189,
`AddRmsNorm`), so the rewrite was dormant
by construction and no `Op::FusedBiasRope` node could exist. Rather than keep an unreachable arm,
the rule, the op and the capability tag were removed. The bias+rope work it described is covered by
the builder-built decode nodes: Metal/CUDA `attn_bias_rope_store` folds 3 biases + 2 ropes + 2 KV
stores into one kernel — a strictly more aggressive version of the same idea. The invariant that
matters is the *gating* (fusion can never invent an op its backend did not claim), not this
particular pattern: a future backend with a standalone bias+rope kernel would re-add the rule
together with its capability tag.

For contrast, the *builder-built* decode fusion (not this pass) collapses ten nodes into two:

<figure class="book-figure">{{#include ../figures/20-qkv-fusion.svg}}</figure>

*Figure 20.2 - the builder-built decode fusion: ten dispatches per layer become two, because one kernel does the bias, the rope and the KV store.*

### 2.4 The gating story: who may fuse what

The pass never decides alone. Every rewrite is gated by the *target backend's own* answer to
`supports_fused(&FusedOp)`, and the three capability tables currently read:

| backend | `supports_fused` claims | consequence for the pass |
|---|---|---|
| CPU | `SwiGLU` | silu+mul folds on CPU too — one node, executed as one single-pass vector kernel (§3.4) |
| Metal | `SwiGLU` | silu+mul folds (the kernel is `swiglu_f32`) |
| CUDA | `SwiGLU`, `AddRmsNorm` | silu+mul folds; a decode residual `Add -> RmsNorm` boundary is rewritten in place into the two-input `Op::RmsNorm` (#1189) |

The #1189 rule (`graph/add_rms.rs`) is the pass's only non-SwiGLU rewrite. It reuses **both**
node slots: the `Add` becomes the fused two-input `Op::RmsNorm` (`[2*d, 1, 1, 1]`: `y` at offset
0, `h` at `d`), the `RmsNorm` becomes the residual window (`Op::View` at `d`, or a zero-offset `y`
view for the output norm), `y` readers are rewired to the fused node and residual readers to the
window. Node ids, count and order stay unchanged. It fires only when the backend claims
`FusedOp::AddRmsNorm`, **every** non-input node is assigned CUDA, every layer-tagged activation
node has one token row (excluding the G3-tail prefill graph), the norm's readers are the matmul
group and the add's other readers are candidate adds. The CUDA backend preserves the `MmqCache`
across the no-op `Op::View` so the in-place window does not cost a standalone quantize; see
`docs/COMPUTE-GRAPH-DESIGN.md` §5.2 and record 234.

Why does the *decoder-side* `FusedQKV`/`FusedFFN` not appear in this table, even though they are
fused ops? Because they are not produced by this pass at all. The division of labor:

- **The builder** decides *topology*: when `CParams.fuse_qkv` / `fuse_ffn` are on (decode, GPU,
  concat weights available, `nf ≤ 16384` for FFN), it emits `Op::FusedQKV` / `Op::FusedFFN`
  nodes *directly* (`models/qwen2/graph.rs:` and `236-262`). When they are off it emits
  the decomposed chain — **and the FFN branch deliberately builds `silu` + `mul` rather than a
  `swiglu` node**, with the in-code comment "built as silu+mul so the fusion pass folds it"
  (`src/models/qwen2/graph.rs:336`). One builder, two shapes, one downstream pass.
- **The FusionPass** decides *local rewrites* on whatever graph it is handed — model-built or
  test-built — using only pattern + capability.

This split is what makes **double fusion impossible** by construction. Double fusion would mean
fusing an already-fused node again — e.g. wrapping `FusedQKV` in another pattern. It cannot
happen here, for three independent reasons:

1. The pass's patterns match only *decomposed* ops (`Mul`, `Silu`). Fused nodes
   (`SwiGLU`, `FusedQKV`, `FusedFFN`, …) are not triggers, so a rewritten graph matches nothing
   the second time around — the pass is **idempotent**.
2. The pass runs **exactly once** per build, at a single call site right after
   `assign_backends` (§3.2). There is no loop that could re-run it on its own output.
3. Fused nodes produced by the builder contain no sub-nodes to fold — `FusedQKV` is one node
   whose "insides" live inside a Metal/CUDA kernel, invisible to a graph pattern matcher.

And the reason gating matters at all: a fusion applied to a backend without the kernel would
produce an op *no* engine can execute — the graph would abort at run time (loudly, per the
convention above, but still uselessly). Gating at the source means the graph only ever contains
ops its assigned backend claimed.

### 2.5 The env toggles: fusion as a first-class A/B experiment

Both builder fusions are controlled by environment variables that the **application** resolves
once at startup (`EngineConfig::from_env`, `src/config.rs:346-359`); the builder reads
`config::get()` and never calls `std::env` itself:

```
MINFER_NO_FUSE_QKV=1  →  CParams.fuse_qkv = false  →  builder emits the decomposed QKV chain
MINFER_NO_FUSE_FFN=1  →  CParams.fuse_ffn = false  →  builder emits matmul + silu + mul + matmul
```

A third topology switch exists: `MINFER_FFN_COMPOSITION=1` builds the D2 *composition*
(`fused_ffn_composition`) instead of `Op::FusedFFN`, on CUDA only (elsewhere it is ignored with
a warning). It is **not** a `CParams` field, so it sits outside the reuse identity — set it
before the process starts.

`fuse_qkv`/`fuse_ffn` are fields of `CParams`, which is part of `GraphParams`, which is the
*entire* input to graph reuse. Flip either env var and start a new process; three things follow,
mechanically:

1. The reuse check `try_reuse` fails (params differ) → the graph is **rebuilt** with the new
   topology. Toggling fusion can never leave a stale fused graph in place.
2. The rebuilt graph has different nodes (fused vs decomposed) — the two graphs are a valid A/B
   pair, and the experiment is cheap: same binary, same model file, one flag. It does need a new
   process, because the config is resolved once and `GraphParams` is fixed per load.
3. The comparison is **bit-identical**, not approximately equal. Fused kernels were written to
   produce exactly the same bits as the decomposed chain; the G4/G5 records measured
   fused-vs-unfused logit differences of **0.000** on 0.5B and 7B
   (`COMPUTE-GRAPH-DESIGN.md` §17 G4/G5), and the test `fused_qkv_matches_unfused_decode`
   asserts it (§4).

That bit-identity has one famous footnote — the `~1e-6 noise lesson` (plan doc deviation 26):
during bring-up, a test ran the *unfused* graph **without** the FusionPass, so `silu` and `mul`
executed as two separate kernels. The result differed from the fused path by ~1e-6 relative
noise (two float roundings vs one, amplified across large intermediate values), and the
bit-identity assertion "failed" for a reason that had nothing to do with the fused kernels.
The resolution is a rule, not a workaround: **the real forward path always runs FusionPass** —
the only difference between the A and B sides is which nodes the *builder* emitted, never
whether the pass ran. An unfused graph that skipped the pass would not be "more primitive"; it
would be *wrong as a reference*. For the #1189 residual-add rule (a pass rewrite with no builder
flag and no env toggle) the unfused reference is the previous binary, whose graph has the same
`Add -> RmsNorm` pair the pass rewrites; the kernel-level parity gate plus the greedy identity
(`bench_matrix.py` identity arms) pin the equivalence.

## 3. Implementation

### 3.1 Data in / data out

**In:** the freshly built `ComputeGraph` (doc 05) — every node carries `op` (with full payloads),
`src` (input node ids), `out_shape`/`out_dtype`, and `backend: Option<Backend>` where `None`
means "undecided" (`Backend` is a re-export of the registry handle — `src/graph/mod.rs:110`). Plus
the **registry** (`src/graph/registry.rs`): which backends this build contains, their names,
capability records and priority order — and, per allocator, which of them are *enabled* (Metal on
macOS when available and all weights registered; CUDA when the feature is on and a device exists).

**Out:** the same graph object, mutated in place:

- every node has `backend: Some(…)`,
- some `Mul` nodes are now `Op::SwiGLU` nodes with re-routed `src = [gate, up]`,
- nothing else: no node is added or removed, no shape changes, build order is untouched. The
  orphaned `Silu` nodes are still in the list — they only die at allocation time.

The subsequent stages consume exactly this: `alloc_graph` (doc 07) uses the backends to pick
pools and gives orphans nothing; `split_graph`/`execute` (doc 08) uses the backends to cut
splits and dispatch.

**Where the stage physically runs:** inside the model's `forward_cached` — the first place a
forward needs a graph. The sequence there is `try_reuse → build → register weights → enable
backends → assign_backends → FusionPass → alloc_graph → replace_graph`
(`src/models/qwen2/graph.rs:`). Note the pipeline lives in *model* code, not the
scheduler: the scheduler provides `assign_backends`, but the model orchestrates, because only
the model knows whether its weights made it onto the GPU.

### 3.2 Key code

**The whole assignment policy** — `src/graph/scheduler.rs:`:

```rust
/// Assign every node to the best backend that supports it (capability
/// driven via the allocator's backend registry).
pub fn assign_backends(&self, graph: &mut ComputeGraph, alloc: &GraphAllocator) {
    for node in &mut graph.nodes {
        if node.backend.is_some() {
            continue; // keep explicit assignments
        }
        node.backend = alloc
            .supports_for(&node.op, node.out_dtype, node.layer)
            .or(Some(BackendTag::CPU));
    }
}
```

Three lines of policy, each deliberate. The loop is order-independent — each node is asked on
its own, so the result cannot depend on graph traversal order. The `continue` keeps any explicit
assignment (tests use it; the production builder assigns none). The `.or(Some(CPU))` fallback
makes the assignment *total*: every node leaves with a backend even if `supports_for` returned
`None`. That cannot hide an unsupported op — the CPU backend's `execute_node` has an explicit
`Err` arm for ops it has no kernel for (§3.4) — it just guarantees the *abort names the right
node* instead of crashing on an `Option` unwrap.

**Where the priority actually lives** — `src/graph/alloc.rs:`, trimmed:

```rust
/// Which backend may take a node of `(op, dtype)` that belongs to `layer` — the
/// assignment rule with the E5 offload policy and F4's backend fence applied.
pub fn supports_for(&self, op: &Op, dtype: DType, layer: Option<usize>) -> Option<Backend> {
    let eligible = |b: &dyn BackendTrait| super::backend_takes(b, op, dtype);
    let device_ok = /* E5: is this node's block on the device? */;
    if device_ok {
        // F4: the registry's **priority** order, not a statement order here.
        for &backend in super::registry::registry().by_priority() {
            if backend == Backend::CPU {
                continue; // the fallback, tried below even when device_ok is false
            }
            if !self.filter.allows(backend) {
                continue; // `--backend` / `MINFER_BACKENDS` fenced it off
            }
            if let Some(pool) = self.pool(backend) {
                if eligible(pool) {
                    return Some(backend);
                }
            }
        }
    }
    if self.filter.allows(Backend::CPU) && eligible(&self.cpu) {
        return Some(Backend::CPU);
    }
    None
}
```

**The order is data, not statement order.** `Backend` is a `Copy` handle into a fixed id space
(`src/graph/registry.rs:`: `CPU = 0`, `METAL = 1`, `CUDA = 2`) and the registry holds the
entries in **priority** order — Metal 300, CUDA 200, CPU 100 (`PRIORITY_METAL` / `PRIORITY_CUDA` /
`PRIORITY_CPU`, `src/graph/registry.rs:`). `by_priority()` is that list, so the assignment
preference is one table rather than the order of `if` blocks in this function.

`enable_metal()` / `enable_cuda()` still populate the allocator's per-backend pools (model code
calls them only when its own weight gates passed, §2.1); a backend with no pool is skipped, and
`self.filter` is the F4 fence. A backend this build does not contain is not in the registry at
all, so the old `#[cfg]`-gated questions are gone — but the **order and the answer are
identical**, which is what the registry's own pinning test
(`graph::registry::tests::the_registered_set_and_priority_order_are_pinned`) asserts. The
contract — the two orders, the name surface and the three startup refusals — is
`docs/BACKEND-REGISTRY-DESIGN.md`; this doc only shows how the assignment reads it.

**The contract every backend implements** — `src/graph/backend.rs:`. The full method list
is `docs/ARCHITECTURE.md` §5.1, and the contract around it is
`docs/BACKEND-REGISTRY-DESIGN.md`:

```rust
pub trait Backend: Send + Sync {
    /// Op support by (op, dtype). `supports_fused` gates the fusion pass
    /// (Phase 4) so fused IR nodes are only produced when a kernel exists.
    fn supports_op(&self, op: &Op, dtype: DType) -> bool;
    fn supports_fused(&self, fused: &FusedOp) -> bool;
    fn supports_attn_span(&self) -> bool { false }   // E1: explicit attention windows
    fn weights_bytes(&self) -> usize { 0 }           // E4: what the memory budget is charged
    // ... buffer pool, copy_cells, execute_node, host read/write, synchronize, retire
}
```

The trait has no `name()`: since F4 a backend's identity, id, priority and names live on the
registry's handle and entry (`src/graph/registry.rs`), which is what lets a backend be requested
by name at all.

**A backend's self-description, CPU** — `src/graph/cpu_backend.rs:`:

```rust
fn supports_op(&self, op: &Op, dtype: DType) -> bool {
    if dtype != DType::F32 {
        return false;
    }
    matches!(
        op,
        Op::Input
            | Op::Add
            | Op::Mul
            | Op::Scale(_)
            | Op::Silu
            | Op::Softmax { .. }
            | Op::RmsNorm { .. }
            | Op::QkNorm { .. }
            | Op::MatMul { .. }
            | Op::GetRows
            | Op::RoPE { .. }
            | Op::Attn { .. }
            | Op::KvcacheStore { .. }
            | Op::KvcacheLoad { .. }
            | Op::SwiGLU
            | Op::View { .. }
            | Op::Reshape { .. }
            | Op::Permute { .. }
    )
}

fn supports_fused(&self, fused: &FusedOp) -> bool {
    // The SwiGLU rewrite IS applied to CPU nodes (CPU is first in the
    // fusion pass's backend list); `Op::SwiGLU` below executes it as a
    // single pass. bias+rope and batch-matmul are not fused (batch QKV
    // quantize-sharing is a Phase 5+ win).
    matches!(fused, FusedOp::SwiGLU)
}
```

The CPU claims the whole per-layer vocabulary — everything is F32-only, and the `matches!` list
*is* the CPU's capability table. Note `Op::SwiGLU` is claimed but `FusedQKV`/`FusedFFN` are not:
decode fusions are GPU-only (§2.3). The `supports_fused` answer is `true` for `SwiGLU`, so the
pass *does* fold on CPU; what "fused" means there is a single-pass kernel, shown next.

**What a "fused" SwiGLU means on CPU** — `src/graph/cpu_backend.rs:`:

```rust
Op::SwiGLU => {
    // silu(gate) * up, one pass: bit-identical to the old
    // vec_silu_f32 + vec_mul_f32 pair (same formula and
    // per-element order) without its full-size temp buffer.
    crate::vec_ops::vec_swiglu_f32(out.len(), out, ins[0], ins[1]);
    Ok(())
}
```

One *node*, one pass (`vec_ops::vec_swiglu_f32`), no intermediate buffer. The earlier form ran
`vec_silu_f32` then `vec_mul_f32` through a full-size scratch copy (`out.to_vec()`); the fused
version computes `silu(gate[i]) * up[i]` in one loop and is bit-identical to that pair (same
formula, same per-element order — pinned by `vec_ops::tests::swiglu_matches_silu_then_mul`).

**Metal's table: the decode fusions and the exact-view gate** —
`src/graph/metal_backend.rs:`:

```rust
fn supports_op(&self, op: &Op, dtype: DType) -> bool {
    match op {
        Op::Input => true,
        Op::Add | Op::Mul | Op::Silu | Op::RmsNorm { .. } | Op::QkNorm { .. } | Op::SwiGLU => {
            dtype == DType::F32
        }
        Op::MatMul { .. } => {
            matches!(dtype, DType::F32) // activations are f32; weight type in meta
        }
        Op::GetRows | Op::RoPE { .. } | Op::Attn { .. } => dtype == DType::F32,
        Op::KvcacheStore { .. } | Op::KvcacheLoad { .. } => dtype == DType::F32,
        Op::FusedQKV { .. } | Op::FusedQkvNorm { .. } | Op::FusedFFN => dtype == DType::F32,
        // Only an exact view (offset 0): Metal's kernels take a buffer and a
        // length with no element offset, so an offset window is refused.
        Op::View { offset, .. } => *offset == 0,
        Op::Reshape { .. } | Op::Permute { .. } => true,
        Op::Scale(_) | Op::Softmax { .. } | Op::BatchMatMul => false,
        // D3-8 class 2 (#844): the mixed-quant decode QKV epilogue, once per
        // q/k/v section over three separate matmul buffers.
        Op::QkvBiasRopeStore { .. } => dtype == DType::F32,
    }
}

fn supports_fused(&self, fused: &FusedOp) -> bool {
    // swiglu_f32 is the only fusion-pass kernel. The bias+rope+store
    // capability is a build-time fused node (FusedQKV/FusedQkvNorm), not a
    // FusionPass target, so it is not advertised here.
    matches!(fused, FusedOp::SwiGLU)
}
```

The remaining negative arms are design statements, not gaps: `Op::Scale`/`Op::Softmax`/
`Op::BatchMatMul => false` are deferred or decomposed by other means, and `Op::View` is an
*exact*-view gate rather than a backend-level no. Metal claims every builder decode fusion
(`FusedQKV`, `FusedQkvNorm` — the Qwen3 per-head-norm variant — `FusedFFN`) **and** the
mixed-quant `QkvBiasRopeStore` epilogue in f32 since #844; the model builder asks the registry
per layer (`qwen2`'s `mixed_quant_epilogue_ok`), which is why a mixed-quant layer no longer
falls back to the unfused chain.

**CUDA's table differs where its kernels differ** — `src/graph/cuda_backend.rs:supports_op`,
trimmed to the interesting arms:

```rust
/// Capability matrix (docs/CUDA-BACKEND-DESIGN.md §4.3): the full per-layer
/// chain runs on CUDA, including the embedding/tail gather and the decode
/// fusions FusedQKV/QkvBiasRopeStore/FusedQkvNorm/FusedFFN. Scale, Softmax
/// and BatchMatMul have no kernels and stay on the CPU backend; weight-quant
/// eligibility is the model-level all-weights-registered gate. The standalone
/// RoPE implements both pairings since #735.
fn supports_op(&self, op: &Op, dtype: DType) -> bool {
    if dtype != DType::F32 {
        return false;
    }
    match op {
        Op::Input | Op::Add | Op::Mul | Op::Silu | Op::SwiGLU | /* … */
        Op::MatMul { .. } | Op::Attn { .. }
        | Op::KvcacheStore { .. } | Op::KvcacheLoad { .. } | Op::View { .. } | /* … */
        Op::GetRows
        | Op::FusedQKV { .. }
        | Op::QkvBiasRopeStore { .. }
        | Op::FusedQkvNorm { .. }   // #200: Qwen3's per-head Q/K-norm spine
        | Op::FusedFFN => true,
        Op::RoPE { .. } => true,     // #735: both pairings are implemented
        _ => false,
    }
}
```

The `RoPE` arm is the ledger of a capability that changed: it used to accept only the
`NonInterleaved` layout, and #735 implemented the interleaved pairing too, so the arm is now
`Op::RoPE { .. } => true`. The dtype gate above still answers per node (`dtype != F32` refuses),
which is the property that matters: `supports_op` is a per-node query, not a per-backend yes/no.

**The fusion pass, part 1 — dispatch** — `src/graph/fusion.rs:`:

```rust
/// Run all supported fusions over the graph. Returns the number of nodes
/// rewritten. `backend_for` returns the backend a node is assigned to
/// (used to gate fusions per backend capability).
pub fn run(
    &self,
    graph: &mut ComputeGraph,
    backends: &[&dyn Backend],
    backend_of: &dyn Fn(&ComputeGraph, usize) -> Option<usize>, // node id -> backend index
) -> usize {
    let mut n = 0;
    n += self.fuse_swiglu(graph, backends, backend_of);
    n
}
```

The pass takes the backends *as trait objects* plus a closure mapping node id → index into that
slice. The indirection exists because backends are stored as `Option` fields on the allocator in
cfg-conditional order; the closure is built at the call site where that layout is known. The
`None` case of the closure means "unassigned" — and unassigned nodes are never fused (the gate
treats `None` as `false`, §2.4's promise again).

**The fusion pass, part 2 — the SwiGLU matcher** — `src/graph/fusion.rs:` (inside
`fuse_swiglu`):

```rust
for id in 0..n {
    if !matches!(graph.node(id).op, Op::Mul) {
        continue;
    }
    let mul = graph.node(id);
    if mul.src.len() != 2 {
        continue;
    }
    let (s, y) = (mul.src[0], mul.src[1]);
    let is_silu = |x: usize| matches!(graph.node(x).op, Op::Silu);
    let (silu_in, gate, up) = if is_silu(s) {
        (graph.node(s).src[0], graph.node(s).src[0], y)
    } else if is_silu(y) {
        (graph.node(y).src[0], graph.node(y).src[0], s)
    } else {
        continue;
    };
    let _ = silu_in;
    // gate the fusion on the mul node's backend capability
    let ok = match backend_of(graph, id) {
        Some(bi) => backends[bi].supports_fused(&FusedOp::SwiGLU),
        None => false,
    };
    if !ok {
        continue;
    }
    // replace Mul with SwiGLU(gate, up)
    new_ops[id] = Some(Op::SwiGLU);
    if let Some(node) = graph.nodes.get_mut(id) {
        node.src = vec![gate, up];
    }
    replaced += 1;
}
```

Mechanics worth noticing: the rewrite is collected into a `new_ops` staging vector and applied
after the scan, so the matcher never walks a half-mutated graph. The rewrite keeps the *Mul's*
node id and the *Mul's* backend — consumers of the Mul (the down matmul) keep pointing at the
same id and need no edits. The new `src = [gate, up]` re-routes dataflow: `gate` is the Silu
node's *input* (skipping the dead Silu — the `silu_in` binding holds the same value, which is
why the source discards it with `let _ =`), `up` is the other operand. Shapes never change
because `SwiGLU`'s output shape equals the Mul's by definition.

**The second matcher is gone.** The old `fuse_bias_rope` (`RoPE(Add(x, b))` → `Op::FusedBiasRope`)
and its `FusedOp::BiasRope` capability tag were removed (§2.3): no backend claimed the capability,
so the matcher was unreachable code. `run()` now composes exactly one rewrite.

**The call site that wires it all together** — `src/models/qwen2/graph.rs:`, trimmed:

```rust
if !cache.try_reuse(&params) {
    let mut graph = Self::build(model, &params);
    let sched = BackendScheduler::new();
    {
        let alloc = cache.alloc();
        Self::register_graph_weights(model, alloc);
        #[cfg(target_os = "macos")]
        if metal_on { alloc.enable_metal(); }
        #[cfg(feature = "cuda")]
        if cuda_on { alloc.enable_cuda(); }
        sched.assign_backends(&mut graph, alloc);
        // fusion pass gated per node's assigned backend.
        //
        // F4: the backend list and the node → index map come from the allocator's
        // registry view (the enabled entries in identity order), replacing the
        // hand-built vector and its `name() == "cuda"` position lookup.
        let backends: Vec<&dyn Backend> = alloc.fusion_backends();
        FusionPass::new().run(&mut graph, &backends, &|g, id| {
            g.node(id)
                .backend
                .and_then(|b| alloc.fusion_backend_index(b))
        });
        alloc.alloc_graph(&graph).unwrap();
    }
    cache.replace_graph(graph, params);
}
```

This is the stage's place in the pipeline, verbatim: reuse check → build → enable → **assign →
fuse** → allocate → store. The whole block is skipped when `try_reuse` succeeds — assignment and
fusion run *once* per `GraphParams`, which is why they can afford to be thorough. (`Qwen3Graph`
mirrors this block at `src/models/qwen3/graph.rs:`.)

**The reuse identity that makes toggles work** — `src/graph/params.rs:`:

```rust
/// Runtime parameters that affect graph construction.
///
/// `gpu` records whether the GPU backend participates — the backend assignment
/// is part of the built graph, so a change (e.g. MPS init between runs) must
/// force a rebuild.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CParams {
    pub n_ctx: usize,
    pub flash_attn: bool,
    pub gpu: bool,
    /// G4 decode QKV fusion enabled (part of the topology: toggling
    /// `MINFER_NO_FUSE_QKV` must force a rebuild).
    pub fuse_qkv: bool,
    /// G5 decode FFN gate+up fusion enabled (part of the topology: toggling
    /// `MINFER_NO_FUSE_FFN` must force a rebuild). Decoupled from `fuse_qkv`
    /// so A/B-ing one fusion does not flip the other.
    pub fuse_ffn: bool,
    /// E2: attention must read the explicit span (multi-sequence / non-zero start).
    pub explicit_span: bool,
    /// C8b S2: the window is a list of cell runs (`kv_map` input).
    pub kv_map: bool,
    /// E5: leading blocks the device holds (`usize::MAX` = all).
    pub gpu_layers: usize,
    /// C4: storage format of the persistent KV regions.
    pub kv_format: KvFormat,
}
```

and the comparison that consumes it — `src/graph/cache.rs:`:

```rust
pub fn try_reuse(&mut self, params: &GraphParams) -> Result<bool, String> {
    let Some(pos) = self.graphs.iter()
        .position(|(p, _)| Self::params_match(p, params)) else {
        return Ok(false);
    };
    let (_, graph) = self.graphs.remove(pos);
    self.alloc.alloc_graph(&graph)?;      // re-map; can fail the budget gate
    self.graphs.insert(0, (params.clone(), graph));
    Ok(true)
}

fn params_match(a: &GraphParams, b: &GraphParams) -> bool {
    a.n_tokens == b.n_tokens
        && a.n_out == b.n_out
        && a.gtype == b.gtype
        && a.cparams == b.cparams
        && a.weights_version == b.weights_version
}
```

`a.cparams == b.cparams` is derived `PartialEq` over *all nine fields* — `gpu`, `fuse_qkv`,
`fuse_ffn` included. That one derived impl is why every toggle in this doc is a rebuild instead
of a silent stale-graph reuse. The dedicated test
`fuse_flags_are_part_of_the_reuse_identity` (cache/tests.rs:36) flips each flag and asserts
non-reuse.

**Where fusion orphans die** — `src/graph/scheduler.rs:` (doc 08's executor, forward
pointer):

```rust
if node.is_input() {
    continue; // data pre-filled by the allocator
}
// dead nodes (no consumers, not outputs) get no buffer — the
// fusion pass can orphan them (e.g. silu folded into SwiGLU);
// they are skipped, not executed
let Some(br) = alloc.node_buffer(id) else {
    continue;
};
```

The comment is the contract between this stage and the next two: the fusion pass is allowed to
leave garbage nodes in the graph *because* the allocator (doc 07) refuses to give dead nodes
buffers and the executor (doc 08) skips bufferless nodes. Cleaning them out of the node list
would mean renumbering every node id — the riskier operation by far.

### 3.3 Design choices (why this shape and not another)

**Q1: Why is `supports_op` a per-backend query instead of a global capability table?**

The obvious alternative is a central table — `SUPPORTS: [(Op, Backend, bool); N]` — that the
scheduler reads. It looks simpler and it rots faster: every new backend must be threaded into
the table, every new op must be threaded into the table, and the two edits happen in different
files with no compiler help linking them. The trait inverts that: a **capability table is
replaced by a type**. Adding the CUDA backend meant implementing `Backend` (including
`supports_op`/`supports_fused`) and writing its registry entry. The scheduler's assignment code
and `supports_for` have not changed for it at all since F4 (the loop reads the registry's
priority list; the CUDA enable call is cfg-gated model-side). The compiler enforces
completeness: a backend that forgets to answer for an op answers `false` via its own `match`
exhaustiveness (and the enum's missing-arm error), never "table out of date". It also lets
capability be *stateful in a legitimate way* — Metal's yes depends on which kernels its GPU
supports at runtime, CUDA's RoPE answer depends on the payload style — which a static table
cannot express.

**Q2: Why does fusion run *after* assignment?**

Because gating needs an answer to "fused for *whom*?", and only assignment provides it. The
pass's gate is literally `backend_of(mul_node) → supports_fused(...)`. Fuse before assignment
and the pass would have to guess a backend (fusing against Metal and CUDA "just in case") or
fuse unconditionally (producing a fused node its eventual owner cannot execute — aborting the
run later, or worse, tempting someone to add a fallback). Assignment-first means each node's
rewrite is decided by the engine that will actually run it; the graph can never contain a fused
op its owner didn't claim. There is a bonus: the order is safe in the other direction too,
because every fused op the pass can produce (`Op::SwiGLU`) is itself in all three backends'
`supports_op` — so had assignment somehow run again after fusion, it would be a no-op. The
pipeline relies on the ordering, not on that coincidence.

**Q3: Why is the fusion pass a graph→graph rewrite instead of fusing inside the kernels?**

Four reasons, in descending order of weight:

1. **Kernels stay single-purpose.** `swiglu_f32` exists because one Metal kernel computes it;
   the CPU instead runs two vec passes inside one node. Both decisions are *backend-internal*
   and can change (the plan doc calls for a single-pass CPU kernel) without touching the IR,
   the scheduler, or any other backend. Fusion-in-kernel would instead mean every backend
   re-implements pattern detection over raw buffers.
2. **The IR stays inspectable.** After this stage the graph still prints as nodes with names,
   ops and backends — which is what `--dump-graph-json`, the DOT export, the P2 trace and the
   live viz server show (§4). Debugging "why is decode slow" becomes reading a graph, not
   decoding backtrace soup.
3. **Verification becomes A/B on graphs.** Fused vs unfused is two `GraphParams` and one env
   var, executed through the same scheduler, compared bit-for-bit (§2.5). If fusion happened
   opaquely inside kernels, the "unfused" reference would be unreachable — there would be
   nothing to compare against.
4. **Downstream stages see the truth.** The allocator sizes and shares buffers for the *fused*
   graph (no buffer for the dead Silu), the splitter draws splits around the *fused* node, and
   the executor dispatches exactly what was planned. A kernel-internal fusion would make all
   three plan against a graph that lies.

**Q4: Why are fused ops (and `gpu`) part of the reuse identity?**

Reuse exists so decode steps don't rebuild the graph; it is *safe* only if equal params
guarantee an identical graph. Fusion decisions are topology: a fused decode graph and an
unfused one are different graphs by any structural measure. Since `try_reuse` compares params
*only* (deliberately — node-by-node structural comparison was rejected as unnecessary given
deterministic building, `COMPUTE-GRAPH-DESIGN.md` §6), the fusion switches must ride along in
those params or the cache could hand back a graph that contradicts the current configuration:
you'd set `MINFER_NO_FUSE_QKV=1` for your A/B run and the engine would quietly reuse the fused
graph — the experiment would show "no difference" and teach you nothing. Determinism and
A/B-ability are the same requirement viewed from two sides: identical params ⇒ identical fusion
decisions ⇒ identical topology ⇒ reuse is sound *and* toggles are observable.

**Two smaller choices worth naming:**

- *Why is priority hardcoded as if-block order instead of a sorted backend list?* — **F4 reversed
  this.** The ordered list is now the registry's `priority` field (`PRIORITY_METAL` 300 /
  `PRIORITY_CUDA` 200 / `PRIORITY_CPU` 100, `src/graph/registry.rs:`), for the reason the
  old argument missed: once `Backend` is a *handle* rather than an enum variant, the order has
  more than one reader — the assignment pass, the fusion pass's node → index map, and the
  exporters — so one table is what keeps them from disagreeing. The if-chain was readable; it
  was also the beginning of three copies. The contract is
  `docs/BACKEND-REGISTRY-DESIGN.md`.
- *Why does the pass keep orphans instead of removing them?* Removal renumbers node ids, which
  invalidates every stored `src`, every output id, the trace bookkeeping — all to save a
  skipped iteration at execution. Leaving them costs one `continue` per orphan (§3.2, last
  excerpt) and zero risk.

### 3.4 Pitfalls & invariants

- **Assignment is total and final.** Every node exits this stage with a backend, and no stage
  after this may change it. Execution errors are `Err` + abort: the CPU backend's arm for ops
  it cannot run says so in its error text —
  `cpu_backend.rs:`:

  ```rust
  Op::BatchMatMul
  | Op::FusedQKV { .. }
  | Op::QkvBiasRopeStore { .. }
  | Op::FusedQkvNorm { .. }
  | Op::FusedFFN => Err(format!(
      "op {:?} unsupported on CPU (fusion not enabled for it)",
      node.op
  )),
  ```

  ("fusion not enabled for it" — i.e. if you ever see this error, a fused node reached a backend
  that never claimed it: a gating bug, not a runtime condition. `docs/GPU_SAFETY.md` rule 1 is
  the convention; this arm is the CPU-side enforcement.)
- **The fusion pass must run — on every path, including the "unfused" one.** The deviation-26
  lesson (§2.5): a graph that skips FusionPass is not a valid reference for bit-identity
  experiments, because two-kernel silu+mul differs from one-kernel swiglu by ~1e-6 float noise.
  That is why the JSON export path (`src/graph/json.rs:92`, `build_runtime_graph`) re-runs
  assign + FusionPass — so a dumped graph matches what actually executed — and why the test
  helper in `fused_qkv_matches_unfused_decode` runs the pass on both sides.
- **Double-fusion is impossible by construction** (§2.4): patterns match only decomposed ops,
  the pass is idempotent, it runs once per build, and builder-fused nodes have no graph-visible
  insides. If you add a third fusion pattern, preserve all four properties.
- **The pass has exactly one rule.** `RoPE(Add)` → `FusedBiasRope` was removed (§2.3) because no
  backend ever claimed the capability. If a future backend gains a standalone bias+rope kernel,
  re-add the rule together with its `FusedOp` tag and a test that pins the negative case — the
  gating design is the invariant, and the removed rule is the worked example of what *not* to
  advertise.
- **Fusion never changes shapes or node count.** Orphans stay, ids stay, shapes stay. Anything
  that *does* change the node set (decode fusions) happens in the builder, where shapes are
  computed with full context (`FusedQKV`'s `[nqt+2·nkt, 1]` output, `FusedFFN`'s `[2·nf, 1]`).
  Keep that boundary: pattern pass = local substitution, builder = structural change.
- **GPU feasibility is a precondition, not a per-node property.** `supports_op(Metal)` says
  nothing about whether the *weights* are resident; that is the model-level all-or-nothing gate
  (`weights_on_gpu`, qwen2/graph.rs:824) feeding `metal_on`, feeding `enable_metal()`. A
  backend enabled without its weights would abort at the first matmul with "weight not
  registered" — loud, but avoidable.
- **In-place aliasing interacts with fusion only indirectly** (full story in docs 07/08): the
  fused `SwiGLU` reads gate and up as separate inputs on GPU, while `Op::Silu` and `Op::RoPE`
  are the ops with in-place aliasing rules. Fusion *removes* Silu nodes (orphaning them), which
  slightly reduces the number of aliased buffers — a quiet benefit for the allocator.

## 4. Observe & verify

- **`MINFER_GRAPH_TRACE=1`** prints the split map and a per-op/per-backend node census at
  execute time (`scheduler.rs:`), e.g. `op SwiGLU  backend Metal  x24` — the direct
  output of this stage: 24 folded nodes, one per layer, on their assigned backend.
- **`MINFER_NO_FUSE_QKV=1` / `MINFER_NO_FUSE_FFN=1`** switch the builder's decode fusions off
  for one run; combined with the trace (or the decode throughput line) they are the A/B switch,
  and the rebuild they force is the mechanism §2.5 describes.
- **`--dump-graph-json <file>` / `--dump-graph <dot>`** rebuild the graph through
  `json.rs::build_runtime_graph` — explicitly *"build → assign → FusionPass"*
  (json.rs:) — so the exported node list shows the fused ops (`"swiglu"`, `"fused_qkv"`)
  and each node's backend, i.e. a picture of this stage's output. `MINFER_TRACE` /
  the `viz` server show the same graph live, with per-node data.
- **`MINFER_OP_PROFILE=1`** (Metal) prints host-encode time per op after the run
  (metal_backend.rs:, 224-242) — the dispatch cost that fusion removes, made visible.
- **`MINFER_DISABLE_MPS=1`** forces `metal_on = false` and shows the priority chain collapsing
  to CPU (everything in the trace census becomes `backend CPU`).
- **Tests** (all `cargo test`): `fusion.rs` — `swiglu_fusion_applies_when_backend_supports`
  (rewrite happens, `src == [gate, up]`), `swiglu_fusion_skipped_when_backend_does_not_support`
  (unassigned node ⇒ no fusion); `vec_ops::tests::swiglu_matches_silu_then_mul` (the CPU
  single-pass kernel is bit-identical to the old silu+mul pair);
  `cache.rs::fuse_flags_are_part_of_the_reuse_identity` (flag flip ⇒ no reuse);
  `qwen2/graph.rs::fused_qkv_matches_unfused_decode` (fused nodes present iff gated on, logits
  **bit-identical**, plus per-layer output comparison); the tail-reduction test asserts the
  SwiGLU node exists and consumes the gate/up matmuls (qwen2/graph/tail_tests.rs:) — the pass is
  exercised on every graph-level test run, not just the fusion unit tests.

## 5. Cross-references

- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) §4.3 (the assign → fuse → alloc → execute
  pipeline), §4.5 (invariants 4–5: aliasing, dead nodes), §5.1–5.3 (Backend trait, selection
  rules, GPU safety) — the condensed version of this doc.
- [`docs/COMPUTE-GRAPH-DESIGN.md`](../COMPUTE-GRAPH-DESIGN.md) §5 (fusion rules incl. the
  deferred BatchMatMul), §7 (Metal per-op mapping — where `Op::SwiGLU`'s kernel comes from),
  §17 rows G4/G5 (decode fusion measurements: 10→2 and 4→2 dispatches, +11%/+3% on 0.5B,
  fused-vs-unfused diff 0.000) and deviation 26 (the ~1e-6 FusionPass-must-run lesson).
- [`docs/GPU_SAFETY.md`](../GPU_SAFETY.md) — the Err-not-fallback convention this stage's
  build-time assignment exists to honor.
- Doc 05 (builder: where decomposed vs fused topologies come from) · doc 07 (allocator: what
  happens to fusion orphans) · doc 08 (scheduler: splits and cross-backend copies that
  assignment makes deterministic) · doc 13 (decode loop: why assign+fuse run once, not per
  token) · doc 14/15 (Metal/CUDA: the kernels behind the capability tables).

← [05 — Graph build: the IR and the builder](05-graph-builder-ir.md) · [Index](./index.md) · [07 — Memory allocation: liveness and the KV regions](07-allocator-liveness-kv.md) →
