<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/minfer-logo-dark.svg">
    <img src="assets/brand/minfer-logo-light.svg" alt="minfer" width="300">
  </picture>
</p>

<p align="center">A minimal local inference engine for large language models, built from scratch in Rust.</p>

<p align="center">

[![Rust](https://img.shields.io/badge/lang-Rust-orange?logo=rust&logoColor=white)](#)
[![Rust edition 2021](https://img.shields.io/badge/edition-2021-informational)](#)
[![License](https://img.shields.io/badge/license-MIT-blue)](#)
[![Language](https://img.shields.io/github/languages/top/yusiwen/minfer)](#)
[![Conventional commits](https://img.shields.io/badge/conventional--commits-%E2%9C%93-green)](#)
[![Apple MPS](https://img.shields.io/badge/Apple-MPS-blue?logo=apple&logoColor=white)](#)
[![CUDA](https://img.shields.io/badge/CUDA-opt--in-brightgreen)](#)
[![CI](https://img.shields.io/github/actions/workflow/status/yusiwen/minfer/ci.yml?branch=master&logo=githubactions&label=CI)](#)

</p>

minfer runs GGUF language models locally on CPU, Apple Metal, and NVIDIA CUDA. It has handwritten
kernels, minimal runtime dependencies, and no machine learning framework dependency. Use it as a
CLI, an OpenAI-compatible HTTP server, a graph visualizer, or a Rust library.

**📚 Documentation:** the [full project docs](https://yusiwen.cn/minfer/) cover architecture, the
compute graph, backends, and tooling. New here? [Build minfer](#build), then [run a model](#usage).

![minfer CLI conversation (Qwen3-0.6B, Qwen3-0.6B-Q8_0)](docs/cli-conversation.png)

## Features

> More detail: [docs/FEATURES.md](docs/FEATURES.md) — also on the
> [docs site](https://yusiwen.cn/minfer/FEATURES.html).

- **Declarative compute graph** — the forward pass is described as a graph and run by a scheduler, an
  approach inspired by llama.cpp. The graph is built once for a set of build parameters, reused across
  decode steps, and can be exported in Graphviz DOT format.
- **Graph visualizer** — `minfer viz <model>` serves a browser page with the operator graph, a
  higher-level pipeline view, and live inference.
- **GGUF v3 loader** — reads single and split files, memory-maps weights, and shares them with the
  GPU without copying.
- **Tokenizer** — byte-level BPE (byte-pair encoding) built from GGUF metadata, with no tiktoken
  dependency. Special-token handling matches llama.cpp exactly.
- **CPU** — AVX2 and NEON+SDOT kernels plus a persistent thread pool. All eight quantized dot
  products use SIMD (single instruction, multiple data) on NEON+SDOT; five do on AVX2 (Q4_0, Q8_0,
  Q4_K, Q5_K, Q6_K).
- **Metal** — fused flash attention, simdgroup matrix-multiplication kernels, a precompiled
  `.metallib`, and an f16 (16-bit float) key-value (KV) cache.
- **CUDA** — CUDA builds use an int8 tensor-core prefill path by default, along with flash attention
  and CUDA Graph capture. CUDA is opt-in at build time; see [Performance](#performance).
- **Models** — Qwen2/Qwen2.5, Qwen3, and Llama 3.1/3.2/3.3 (dense). They use grouped-query attention
  (GQA), SwiGLU feed-forward layers, rotary position embeddings (RoPE), and RMSNorm. Qwen3 adds a
  head dimension independent of the hidden size and per-head query/key normalization; Llama 3.x
  shares weights between its output layer and token embeddings, has no attention bias, and uses its
  own stop tokens.
- **Formats** — Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and Q6_K weights on CPU, CUDA, and
  Metal, plus 2-D f16/bf16 weights. Norms and biases use f32 or f16.
- **CLI and server** — a multi-turn CLI (`--cnv`) that prefills only new turns and can save sessions;
  an OpenAI-compatible HTTP server (`serve`) with streaming `/v1/chat/completions` and multiple slots.
- **Tools** — resumable downloads from the Hugging Face Hub or Ollama, plus `bench`, `convert`,
  `quantize`, and `split`.

> Supported models and quantization formats: [docs/SUPPORT-MATRIX.md](docs/SUPPORT-MATRIX.md) — also
> on the [docs site](https://yusiwen.cn/minfer/SUPPORT-MATRIX.html).

## Interactive Web Visualization (viz/)

`minfer viz <model>` serves an interactive view of the inference graph in the browser. A toolbar
switch offers two views of the same graph:

- **Operators** — the graph at tensor level: one node per operator, one edge per tensor. Nodes are
  colored by backend and data magnitude; clicking one shows its tensor stats, heatmaps, and top-five
  logits.
- **Pipeline** — a higher-level view where each box is a function or stage
  (`Input → Embedding → [layer loop: RMSNorm → Attention → +Residual → RMSNorm → FFN → +Residual]`
  `→ Final RMSNorm → Logits → [Sampler]`). Layers can be collapsed, clicking a stage drills in, and
  `← Back` steps back; the legend changes with the view. The stages come from the exported graph's
  op and weight names, so the page needs no extra instrumentation and works on the same structure,
  trace, or live data.

A third page, **Shape flow**, leaves the graph abstraction behind and plays one end-to-end forward
pass instead. Jump to [End-to-end shape flow](#end-to-end-shape-flow-vize2ehtml) below.

Both views support playback and live inference over server-sent events (SSE):

![minfer inference graph visualization](docs/viz-demo.png)
![minfer inference pipeline visualization](docs/viz-demo2.png)

- **Live view** — `minfer viz <model.gguf>` (default port 8081; use `--port N` to change it) serves the
  page and the live SSE stream from one process.
- **Exported graph** — `minfer --dump-graph-json graph.json <model> "Hello"`, or pick a built-in
  sample from the page's "Select a sample model" menu.

### End-to-end shape flow (`viz/e2e.html`)

The toolbar's **Shape flow →** link opens a page that plays one forward pass from prompt to next
token. The focus is the shape at every node:

- A small packet travels along the rail of stages, carrying that step's shape and morphing as it
  lands. Every node keeps a badge of the shapes it produced, and the layer block is bracketed as
  `× N layers`.
- The header shows the tensor at the current node, the shape formula with real numbers, and the
  weight's quantization type. The side panel shows the shapes inside a node: split heads,
  `[n_head, nt, n_kv]` scores, and merged heads.
- The text strip shows the prompt and then each sampled token as the animation reaches the sampler.
  A `MINFER_TRACE` export gives real tokens; a plain graph export uses `⟨tok⟩` placeholders.
- The footer tracks the KV cache (prefill writes `nt` cells, and each decode step writes one more),
  and `Prefill`, `Decode`, and `Run` choose what to play.

![minfer end-to-end shape flow](docs/viz-e2e.png)

The stage table and all numbers are derived from the export, not from a per-model table. Qwen3's
Q/K normalization, shared token embeddings, and fused decode nodes therefore appear automatically.

See **[viz/README.md](viz/README.md)** for the full user guide, the JSON format, and all page features.

## Architecture

The full design is in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: module map, compute-graph
pipeline, backend layering, quantization layout, KV cache, and how to add a new architecture or
backend.

minfer loads a GGUF v3 model and selects a model implementation from `general.architecture`. Each
forward pass runs through a compute graph (`ComputeGraph`). The graph is built once for a set of
`GraphParams`, and `GraphCache` reuses it for later steps; whether it can be reused depends only on
those parameters. The scheduler then assigns each op to a backend (Metal, then CUDA, then CPU),
fuses ops that match a pattern, allocates buffers with liveness analysis, and executes the graph in
per-backend splits.

![minfer architecture. The request pipeline (CLI, load GGUF, tokenize prompt, PREFILL, last-token logits) feeds the DECODE loop: sample a token, then either stop with text out or forward one more token and loop. Both forwards run the same cached compute graph, which builds the IR, assigns backends, fuses, allocates and executes in per-backend splits.](docs/assets/architecture.svg)

**Key invariants:**

- KV positions are data, not structure: the graph topology never depends on `n_past`, so decode steps
  reuse the same graph.
- Each layer owns two persistent KV regions (K and V), resolved through `kv_pair(layer)`.
- In-place ops (`Silu`/`RoPE`) alias their input buffer.
- Matrix multiplications follow the GGUF weight layout (`od = shape[1]`, `id = shape[0]`).

**Key modules:** the compute-graph IR, builder, scheduler, backends, and reuse cache are in
`src/graph/`; the per-architecture graphs and loaders are in `src/models/`; `src/gguf.rs` parses
files and memory-maps weights; `src/kernel.rs` and `src/quants.rs` implement quantized matrix
multiplication; `src/metal.rs`/`src/metal/` and `src/cuda.rs`/`src/cuda/` contain the GPU backends
and kernels, with `src/device_tier.rs` for per-device dispatch tiers. Sampling, tokenization, chat
templates, and multi-turn sessions live in `src/sampler.rs`, `src/tokenizer.rs`, `src/template.rs`,
and `src/conversation.rs`. The binary, HTTP server, and visualizer are in `crates/minfer-cli/`.

## Performance

These numbers compare minfer's default CUDA path with `llama-bench` (`ca3d5a3e1`) on an NVIDIA GB10
(DGX Spark). The benchmark uses an f16 KV cache and `n_ctx=4096`. Prefill is `pp2048` (no
generation); decode is `tg128` from an empty KV cache. Values are medians of 3 reps × 5 strict
alternating rounds. `Weights+planes` is resident CUDA memory for the weights plus optional planes.
It does not include the KV cache, the activation pool, or scratch memory.

| Model | Prefill pp2048 | vs llama.cpp | Decode tg128 | vs llama.cpp | Weights+planes |
|-------|------------------|--------------|----------------|-----------------|----------------|
| Qwen2.5-0.5B-Instruct Q4_K_M | 31,488 tok/s | 1.129× (llama 27,878) | 430.7 tok/s | 1.099× (llama 391.8) | 0.93 GiB |
| Qwen3-0.6B Q8_0 | 28,411 tok/s | 1.234× (llama 23,019) | 315.7 tok/s | 1.048× (llama 301.1) | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 29,720 tok/s | 1.324× (llama 22,449) | 413.2 tok/s | 1.134× (llama 364.5) | 1.20 GiB |
| Qwen3-4B Q8_0 | 6,122 tok/s | 1.134× (llama 5,397) | 55.5 tok/s | 1.039× (llama 53.4) | 15.91 GiB |
| Qwen3-4B Q4_K_M | 6,305 tok/s | 1.235× (llama 5,105) | 91.2 tok/s | 1.161× (llama 78.6) | 5.89 GiB |
| Qwen2.5-7B-Instruct Q4_K_M | **4,120 tok/s** | **1.196×** (llama 3,445) | **55.4 tok/s** | **1.165×** (llama 47.5) | 11.81 GiB |
| Qwen2.5-7B-Instruct Q5_K_M | 3,697 tok/s | 1.094× (llama 3,380) | **43.8 tok/s** | **1.024×** (llama 42.8) | 8.23 GiB |
| Qwen2.5-7B-Instruct Q4_0 | 4,019 tok/s | 1.055× (llama 3,809) | 58.3 tok/s | 1.062× (llama 54.9) | 5.44 GiB |
| Qwen2.5-7B-Instruct Q8_0 | 4,091 tok/s | 1.092× (llama 3,748) | 31.0 tok/s | 1.007× (llama 30.8) | 24.87 GiB |
| Qwen3-8B Q8_0 | 3,569 tok/s | 1.036× (llama 3,445) | 29.4 tok/s | 1.013× (llama 29.0) | 30.65 GiB |
| Qwen3-8B Q4_K_M | 3,753 tok/s | 1.169× (llama 3,211) | 50.5 tok/s | 1.097× (llama 46.1) | 11.52 GiB |
| Qwen2.5-14B-Instruct Q4_K_M | **2,039 tok/s** | **1.195×** (llama 1,706) | **26.2 tok/s** | **1.089×** (llama 24.1) | 26.34 GiB |

![minfer vs llama.cpp on Qwen2.5 and Qwen3 (NVIDIA GB10): prefill pp2048 is 1.04–1.32× and decode tg128 is 1.01–1.17× across the twelve measured cells; 1.00× is parity](docs/assets/readme-performance.svg)

*Median throughput divided by llama.cpp in the same measurement window for each row; 1.00× means
parity.*

Prefill is ahead of llama.cpp on every row (**1.036–1.324×**), and decode is too (**1.007–1.165×**).
On an Apple M4 Pro, the Metal backend reaches up to ~4,775 tok/s prefill and ~321 tok/s decode on
Qwen2.5-0.5B Q4_0. The AVX2 CPU reference reaches ~27 tok/s prefill and ~21 tok/s decode on
Qwen2-0.5B.

Runtime switches: `MINFER_MMQ=0`, `MINFER_MMQ_Q6K_EXP=0`, `MINFER_MMQ_Q4K_DSC=0`,
`MINFER_Q4K_DPL=0`, `MINFER_MMVQ_V1=1`, `MINFER_NO_Q40_MMVQ=1`, `MINFER_NO_Q50_MMVQ=1`,
`MINFER_NO_Q80_MMVQ=1`, `MINFER_NO_Q80_P32=1`, `MINFER_NO_SMALL_ID_MMVQ=1`,
`MINFER_NO_ATTN_FUSE=1`, `MINFER_NO_DECODE_A_FUSE=1`, `MINFER_DEVICE_TIER=<key>`.

Their meaning, the benchmark protocol, the source of each measurement window, tolerance classes,
long-context results, and the optimization history are in
**[docs/PERFORMANCE.md](docs/PERFORMANCE.md)**.

## Build

Build requirements: **Rust** (edition 2021). A Nix flake devShell is available via `nix develop`.
Typical builds:

```bash
cargo build --release                             # CPU + Metal (macOS)
cargo build --release --features cuda             # + CUDA backend (NVIDIA GPU)
cargo build --release --features cuda,cuda_static # CUDA with statically-linked cudart
cargo build --release --features debug_dump       # + per-node debug dumps
```

The rest of the build details are in **[docs/BUILD.md](docs/BUILD.md)**: Metal `.metallib`
precompilation, CUDA nvcc and host-compiler auto-detection (`MINFER_CUDA_CCBIN`), supported GPU
architectures (sm_70…sm_121), CUDA 12.8 vs. 13 notes, and cudart linking.

## Use as a library

The engine is the Rust library `minfer`. The binary, HTTP server, and visualizer are in the separate
`crates/minfer-cli` package, which depends on the library. That split is recorded as architecture
decision record [ADR-0082](docs/adr/0082-the-application-layer-is-its-own-package.md).

```toml
[dependencies]
# Not on crates.io yet: depend on a checkout until the first publish.
minfer = { path = "../minfer", default-features = false }
```

The Rust example below loads a model, starts a session, and streams the text of one chat turn.

```rust
use minfer::conversation::TurnParams;
use minfer::engine::{Engine, SessionConfig};
use minfer::sampler::SamplerConfig;

let engine = Engine::load(std::path::Path::new("model.gguf"))?;
let mut session = engine.session(SessionConfig::default());
let params = TurnParams {
    n_predict: 64,
    sampler: SamplerConfig::default(),
    stop_strings: Vec::new(),
    cancel: None,
};
let mut out = Vec::new();
session.chat("hello", &params, &mut |delta| out.extend_from_slice(delta))?;
```

The library also exposes:

- `Session::complete(tokens, …)` — a **raw continuation**. It prefills only the tokens you pass, with
  no template render and no history entry, and reports them in `TurnOutcome::prefill_tokens`. This
  lets a host feed a long prompt in pieces.
- `TurnParams.cancel` / `GenerateParams.cancel` (a `CancelToken`, `minfer::cancel`) — a caller-side
  stop for a turn or a single-shot run. It is checked between tokens, never inside a forward pass,
  and the outcome reports `cancelled`.
- `Engine::load_from_bytes(bytes)` — loads a model the host already holds, without a temp file and
  without copying the buffer; every weight stays a range within it.

The task-ordered guide (features, the three loaders, sessions, cancellation, concurrency, the
single-shot path, and the advanced tier) is in **[docs/LIBRARY-USAGE.md](docs/LIBRARY-USAGE.md)**.
The API contracts and limits are in **[docs/CRATE-API-DESIGN.md](docs/CRATE-API-DESIGN.md)**
(`§Sessions`, `§Failures`, and `§Ownership and lifetime`). `examples/embed.rs` is the example above
and is compiled by CI.

That API document also covers the public tiers (`engine` facade, `advanced` primitives, and
`config`) and their stability promise. [ADR-0079](docs/adr/0079-the-engine-is-a-crate-with-two-api-tiers.md)
covers the tier design, and
[ADR-0081](docs/adr/0081-a-tensor-s-bytes-are-a-backing-handle-plus-a-range.md) covers the bytes
loader.
`default-features = false` builds the engine without the Metal backend; `cargo build --release`
still produces the full binary.

## Usage

The examples use the release binary. Build it first (see [Build](#build)); `cargo run --release -- …`
works the same way.

```bash
./target/release/minfer <model> [prompt] [OPTIONS]

# Cached model by name (no full path needed)
./target/release/minfer qwen2.5-0.5b-instruct-q4_0 "Hello"

# Auto-download from Hugging Face + run (quant auto-detected, splits included)
./target/release/minfer hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-q4_0.gguf "Hello"

# Interactive multi-turn conversation (REPL)
./target/release/minfer --cnv qwen2.5-0.5b-instruct-q4_0

# OpenAI-compatible HTTP server
./target/release/minfer serve qwen2.5-0.5b-instruct-q4_0

# llama-bench-style performance test (pp512 + tg128)
./target/release/minfer bench qwen2.5-0.5b-instruct-q4_0
```

For model formats (local paths, `hf:` and `ollama:` references, and cached names), all ten
subcommands (`info`, `list`, `download`, `viz`, `serve`, `bench`, `specverify`, `convert`,
`quantize`, `split`), and every sampling and conversation option, see
**[docs/USAGE.md](docs/USAGE.md)**.

## License

MIT
