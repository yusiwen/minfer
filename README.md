<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/minfer-logo-dark.svg">
    <img src="assets/brand/minfer-logo-light.svg" alt="minfer" width="300">
  </picture>
</p>

<p align="center">A minimal local LLM inference engine built from scratch in Rust.</p>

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

**📚 Documentation** — the full project docs site (architecture, compute graph, backends, tooling): [yusiwen.cn/minfer](https://yusiwen.cn/minfer/)

![minfer CLI conversation (Qwen3-0.6B, Qwen3-0.6B-Q8_0)](docs/cli-conversation.png)

## Features

> Full detail: [docs/FEATURES.md](docs/FEATURES.md) — also on the [docs site](https://yusiwen.cn/minfer/FEATURES.html)

- **Declarative compute graph** — pure-IR graph + scheduler (llama.cpp-inspired), params-only reuse, DOT export
- **Interactive graph visualization** — `minfer viz <model>`: live SSE inference, per-node stats/heatmaps in the browser
- **GGUF v3 loader** — split multi-part, mmap'd weights shared zero-copy with the GPU
- **Self-contained BPE tokenizer** — from GGUF metadata, no tiktoken; special-token templates match llama.cpp exactly
- **CPU: AVX2 / NEON+SDOT** — all 8 quant dots SIMD'd on NEON+SDOT, 5 of 8 on AVX2 (Q4_0, Q8_0, Q4_K/Q5_K/Q6_K) + persistent thread pool
- **GPU: Metal** — fused flash attention, simdgroup GEMM, precompiled `.metallib`, f16 KV cache
- **GPU: CUDA** — default-on int8 tensor-core MMQ path: **4,120 tok/s @7B q4_K_M prefill (pp2048) = 1.196× llama.cpp**, **55.4 tok/s decode (1.165×)**; Qwen2.5 and Qwen3 rows below (Qwen3-0.6B Q4_K_M decode 1.134×, Q8_0 1.048× after #1108/#1109/#1135/#1142/#1151/#1182/#1185/#1189/#1190/#1194/#1200/#1201; Qwen3-4B/8B rows added by record 226: Q4_K_M decode 1.161×/1.097× (4B/8B), Q8_0 1.039×/0.994× (4B/8B; 8B Q8_0 refreshed in record 234), prefill 1.036–1.235×); CUDA Graph capture, flash attention, memory/speed opt-out gates
- **Qwen2 / Qwen3 / Llama 3.x** — GQA, SwiGLU, RoPE, RMSNorm; Qwen3 decoupled head dim + per-head Q/K norm; Llama 3.x tied lm_head, no attention bias and its own stop set
- **Model download** — Hugging Face Hub / Ollama, resumable
- **Multi-turn conversation CLI** (`--cnv`) — incremental prefill, session persistence
- **OpenAI-compatible server** (`serve`) — `/v1/chat/completions` streaming, multi-slot
- **No ML framework** — pure Rust, minimal runtime deps, all kernels handwritten

> Supported quantization formats & model architectures:
> [docs/SUPPORT-MATRIX.md](docs/SUPPORT-MATRIX.md) — also on the
> [docs site](https://yusiwen.cn/minfer/SUPPORT-MATRIX.html)

## Interactive Web Visualization (viz/)

The inference compute graph can be viewed interactively in the browser. A toolbar switch
offers **two views of the same graph**:

- **Operators** — the layered tensor grid: one node = one operator, one edge = a tensor data
  flow. Nodes are colored by backend + data magnitude, with per-node tensor stats, heatmaps,
  and logits top-5.
- **Pipeline** — a semantic reasoning pipeline: one box = one function/stage
  (`Input → Embedding → [layer loop: RMSNorm → Attention → +Residual → RMSNorm → FFN → +Residual]`
  `→ Final RMSNorm → Logits → [Sampler]`), with collapsible layers, a `← Back` drill-down
  inspector, and a context-aware legend. Stages are derived from the exported graph (op + weight
  name), so it needs no extra instrumentation and works on the same structure/trace/live data.

A third page, **Shape flow**, leaves the graph abstraction behind and animates one end-to-end pass
instead — jump to [it below](#end-to-end-shape-flow-vize2ehtml).

Both views support playback animation and live inference over SSE:

![minfer inference graph visualization](docs/viz-demo.png)
![minfer inference pipeline visualization](docs/viz-demo2.png)

- **Live streaming**: `minfer viz <model.gguf>` (default port 8081; `--port N` to
  change) serves the page + live SSE from a single process.
- **Export a graph**: `minfer --dump-graph-json graph.json <model> "Hello"`; or
  pick a canned sample via the page's "Select a sample model" dropdown.

### End-to-end shape flow (`viz/e2e.html`)

The same exports drive a third page (the toolbar's **Shape flow →** link) that drops the graph
abstraction and plays **one end-to-end forward pass** — prompt in, next token out — so the *shape*
at every node is the subject:

- a small packet travels the rail of stages, carrying that step's shape and morphing as it lands;
  every node keeps a badge of the shapes it produced, and the layer block is bracketed as
  `× N layers`;
- the header shows the tensor at the current node, the shape formula with real numbers, and the
  weight's quantization type; the side panel adds the shapes *inside* a node (heads split,
  `[n_head, nt, n_kv]` scores, heads merged);
- the text strip shows the prompt and then each sampled token as the animation reaches the sampler:
  real tokens with a `MINFER_TRACE` export, `⟨tok⟩` placeholders for a plain graph export;
- the footer tracks the KV cache — prefill writes `nt` cells, every decode step writes one more —
  and `Prefill` / `Decode` / `Run` choose what to play.

![minfer end-to-end shape flow](docs/viz-e2e.png)

The stage table and every number are derived from the export rather than hardcoded per model:
Qwen3's QK-Norm, tied embeddings and a decode graph's fused nodes all come along for free, and the
two graph quirks the page labels — the last layer running at `nt = 1` during prefill, and attention
output width being `n_head × hd` rather than `n_embd` — were found by the shape check that requires
the computed shapes to equal the ones `--dump-graph-json` wrote.

See **[viz/README.md](viz/README.md)** for the full user guide, the JSON format,
and all page features.

## Architecture

minfer is a pure-Rust LLM inference engine with no ML framework dependency.
The full design (module map, compute-graph pipeline, backend layering,
quantization layout, KV cache, adding a new architecture / backend) is
documented in **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

At a glance: a GGUF v3 model is loaded and dispatched on `general.architecture`
to an implementation of the `ModelDef` trait; every forward call runs through a
**declarative compute graph** (`ComputeGraph`) — built once per `GraphParams`,
then reused params-only via `GraphCache` — while the scheduler assigns backends
per op (priority Metal → CUDA → CPU), applies pattern-based fusion, allocates
buffers with liveness analysis, and executes in per-backend splits:

![minfer architecture. The request pipeline (CLI, load GGUF, tokenize prompt, PREFILL, last-token logits) feeds the DECODE loop: sample a token, then either stop with text out or forward one more token and loop. Both forwards run the same cached compute graph, which builds the IR, assigns backends, fuses, allocates and executes in per-backend splits.](docs/assets/architecture.svg)

Key invariants: **KV positions are data** (the graph topology never depends on
`n_past`, so decode steps reuse one graph); each layer owns **two persistent KV
regions** (K and V) resolved via `kv_pair(layer)`; in-place ops (`Silu`/`RoPE`)
alias their input buffer; matmuls follow the GGUF weight layout
(`od = shape[1]`, `id = shape[0]`).

Key modules: `src/graph/` (IR / builder / scheduler / backends / reuse cache),
`gguf.rs` (parser + mmap'd zero-copy loader), `models/qwen2/` (build_graph +
loader), `kernel.rs`/`quants.rs` (quantized matmul), `src/metal/`+`src/metal/kernels/` and
`cuda.rs`+`cuda/kernels/*.cu` (GPU kernels) with `device_tier.rs` (cc-keyed
per-device dispatch tiers), `sampler.rs`/`tokenizer.rs`/
`template.rs` (sampling + tokenization + chat templates), `conversation.rs`
(multi-turn sessions), and `crates/minfer-cli/` for the binary, the HTTP server
and the visualizer. Supported quants:
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K (CPU, CUDA and Metal), 2-D
f16/bf16 weights, and F32/F16 norms & biases.

## Performance

**CUDA — NVIDIA GB10 (DGX Spark, sm_121), default path (2026-12-30):**

Fourteen GB10 windows use the same protocol (record 239 contributes the two refreshed Qwen3-0.6B f16-KV control decode cells plus six opt-in q8_0-KV cells; record 238 contributes prefill controls only — a staging-plane memory fix with no decode row; record 237 contributes eight refreshed decode cells, a depth-2048 decode cell, a `pp512` prefill control and two greedy identities; record 236 contributes its six refreshed decode cells, a `pp512` prefill control and two greedy identities, all six refreshed again by record 237; record 235 contributes its six refreshed decode cells, a `pp512` prefill control and two greedy identities, six of them refreshed again by record 236; record 234 contributes its seven decode cells and `pp512` prefill control, six of them refreshed again by record 235; record 233 contributes its main seven-cell window and a 7B Q8_0 control recheck): minfer at this tree (Rust 1.100.1, CUDA 13.0) vs `llama-bench`
at `ca3d5a3e1`, default env, f16 KV, `n_ctx=4096`; prefill is `pp2048` (no
generation), decode is `tg128` from an empty KV context; medians of 3 reps × 5
strict alternating rounds. The prefill columns of 0.5B / 7B Q4_K_M / 14B Q4_K_M are
[record 216](docs/cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md)'s window
(candidate `0048c9f` / binary `1bd1216c…`; includes the
[#1100](https://github.com/yusiwen/minfer/issues/1100) decode fix,
[#1107](https://github.com/yusiwen/minfer/issues/1107) decode shape gates,
[#1108](https://github.com/yusiwen/minfer/issues/1108) small-id MMVQ shape table,
[#1109](https://github.com/yusiwen/minfer/issues/1109) Qwen3 mixed-quant QKV epilogue and
[#1111](https://github.com/yusiwen/minfer/issues/1111) Q5_0 decode MMVQ path). The
Qwen3-0.6B prefill columns (Q8_0 and Q4_K_M) are re-measured in
[record 218](docs/cuda_optimization_steps/218-positions-cells-i32-memo.md)'s clean window
(candidate `1349b3c` / binary `7ba63973…`, adding #1142's per-input positions/cells i32 memo on top of
#1135's concat epilogue); the Qwen3-0.6B Q8_0 and Q4_K_M decode cells are refreshed in record 239's window below. The Qwen2.5-7B Q5_K_M row is refreshed in
[record 219](docs/cuda_optimization_steps/219-q5k-decode-shape-table.md)'s clean window
(candidate `8eb35cd` / binary `2dea89ed…`, adding #1110's Q5_K decode v1/v2 shape table on top of
#1142; baseline `da779c4` / binary `d548ecb2…`). The four Qwen3-4B/8B rows are measured in
[record 226](docs/cuda_optimization_steps/226-qwen3-4b-8b-rows.md)'s clean window (candidate `386551a` / binary
`d23dc2cc…`, same-window llama `ca3d5a3e1` / binary `ecbf4d5b…`, zero optional-plane skips; 327/506/328/506
planes admitted (4B Q4_K_M/Q8_0, 8B Q4_K_M/Q8_0), none skipped); the Qwen3-4B Q4_K_M decode cell is refreshed in
record 237's window; the Qwen3-8B Q8_0 decode cell is refreshed in record 234's window. The four Q4_K_M rows'
**`Weights+planes` cells** and their **decode cells** are refreshed in
[record 228](docs/cuda_optimization_steps/228-q4k-decode-dense-split-plane.md)'s clean window
(candidate `23ab0222` / binary `6f91e25a…`; base `0b6b53c` / binary `763fd66a…`; same-window llama
`ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips — `q4k_dpl` 112/140/192/12 planes
admitted on Qwen3-0.6B/7B/14B/0.5B, all 7 bars pass; the 14B Q4_K_M decode cell is refreshed again
in record 237's window). The decode cells of Qwen3-0.6B Q8_0,
Qwen2.5-7B Q8_0, Qwen3-8B Q8_0 and Qwen2.5-14B Q4_K_M were refreshed in
[record 232](docs/cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md)'s clean window
(candidate `9bb38d5f` / binary `8f3221f6…`; base `1aabcfd6` / binary `c50c4477…`; same-window llama
`ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips — 253/394/506/628 planes admitted;
all 6 bar checks pass) and are refreshed again, together with the Qwen2.5-0.5B Q4_K_M,
Qwen3-0.6B Q4_K_M and Qwen2.5-7B Q4_K_M decode cells, in
[record 233](docs/cuda_optimization_steps/233-attn-output-pad40-fusion.md)'s clean window
(candidate `5e64e16c` + fixture `52cfa938` / binary `ca5298b4…`; base `b8598752` / binary
`8f3221f6…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips —
253/73/367/396/506/628 planes admitted; seven of the eight pre-registered bars pass — the 7B Q8_0
control missed its ≥0.995 bar at 0.9859× on an outlier baseline arm and passed a fresh clean-window
recheck at 1.0052×, 394 planes admitted / 0 skipped; the same-window llama medians for these rows
differ from the prior windows', so the ratios are same-window as always). The seven decode cells
(Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M, Qwen2.5-7B Q4_K_M/Q8_0, Qwen3-8B Q8_0 and
Qwen2.5-14B Q4_K_M) are refreshed again, together with a Qwen3-0.6B Q8_0 `pp512` prefill control, in
[record 234](docs/cuda_optimization_steps/234-decode-residual-add-rms-fusion.md)'s clean window
(candidate `71e3986f` + fixture `3c9f075a` / binary `b0a13373…`; base `65880449` / binary
`ca5298b4…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips —
73/253/367/394/396/506/628 planes admitted; all eight pre-registered bars pass — primary 1.0094×,
controls 0.9990–1.0256×, `pp512` 1.0026×; the 7B Q8_0 row's numbers were from this window until record 235; the
same-window llama medians for these rows differ from the prior windows', so the ratios are
same-window as always). Six of those decode cells (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0,
Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M) are refreshed again, together with a
Qwen3-0.6B Q8_0 `pp512` prefill control, in
[record 235](docs/cuda_optimization_steps/235-fusedqkv-mmq-preserve.md)'s clean window
(candidate `7472c526` + fixture `05cac3b8` / binary `190a1373…`; base `c38e52f6` / binary
`b0a13373…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips —
73/253/396/3/394/628 planes admitted; all seven pre-registered non-regression floors pass — primary 0.9977×,
controls 1.0005–1.0070×, `pp512` 1.0041×; the bar was the launch census:
Qwen2.5-7B Q8_0 `quantize_q8_0_pad40` 56 → 29/token, 27 fewer launches, no other family count
changed; the same-window llama medians for these rows differ from the prior windows', so the ratios
are same-window as always). Six of those decode cells (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0,
Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M) are refreshed again, together with a
Qwen3-0.6B Q8_0 `pp512` prefill control, in
[record 236](docs/cuda_optimization_steps/236-unfused-swiglu-quant.md)'s clean window
(candidate `40621e8d` + fixture `cefbbbde` / binary `4fc01b99…`; base `6dacaf16` / binary
`cfc4779f…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips —
73/253/396/3/394/628 planes admitted; all seven pre-registered non-regression floors pass — primary 1.0074×,
controls 0.9989–1.0069×, `pp512` 1.0057×; the bar was the launch census:
Qwen2.5-7B Q8_0 `quantize_q8_0_pad40` 29 → 1/token, 28 fewer launches, `swiglu_f32` 952 → 0
replaced by the fused `swiglu_f32_quant_pad40` 952; the same-window llama medians for these rows
differ from the prior windows', so the ratios are same-window as always). Eight of those decode cells (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M,
Qwen3-4B Q4_K_M, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M) are refreshed again, together
with a Qwen3-0.6B Q8_0 depth-2048 decode cell, a `pp512` prefill control and a crossing greedy
identity, in [record 237](docs/cuda_optimization_steps/237-attn-split-live-sibling.md)'s clean window
(candidate `b39c0fd8` + fixture `4d4b5142` / binary `ada111f2…`; base `5bc36811` / binary
`9c11e394…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero optional-plane skips —
367/253/253/471/396/3/394/628/73/253 planes admitted; all ten pre-registered bars pass — primary Qwen3-0.6B Q4_K_M
1.0120×, Qwen3-0.6B Q8_0 1.0091×, depth-2048 1.0072×,
controls 0.9956–1.0048×, `pp512` 0.9956×; the bar was the launch census:
the `gqa_attn_split_partial_hybrid` family drops 28 (`952 → 0`; 36 on 4B, 48 on 14B) launches/token
and the f16 incumbent family is unchanged; the same-window llama medians for these rows differ
from the prior windows', so the ratios are same-window as always).

Record 239's clean window refreshes the Qwen3-0.6B Q8_0/Q4_K_M decode cells from its f16-KV
controls and adds six opt-in q8_0-KV cells (candidate `cffaaf5c` + fixture `ce948f3d` / binary
`efb768f3…`; base `e3cebbe0` / binary `e7f3f11b…`; same-window llama `ca3d5a3e1` / binary
`ba18aeb9…`; zero optional-plane skips — 253/367/253/253/367/394/73/253 planes admitted; all eight
pre-registered bars pass — the two f16-KV controls at 1.0002× / 1.0006×; the opt-in q8_0-KV gain
bars at 1.0070× Qwen3-0.6B Q8_0 tg128, 1.0117× Qwen3-0.6B Q4_K_M tg128 and 1.0081× Qwen3-0.6B Q8_0
depth-2048 against 296.17 / 388.70 / 241.20 tok/s baselines; the packed
`gqa_attn_split_partial_hybrid_q8_0` family drops 952 → 0 launches and totals go 13,566 → 12,614
(Q8_0) / 15,470 → 14,518 (Q4_K_M); a 1,912-token q8_0-KV crossing identity is identical through
the packed re-capture (`6e5c6cbd…`)). `Weights+planes`
is resident CUDA weight memory
(`memory_report.weights_bytes`: raw weights + optional planes; excludes KV, the
activation pool and scratch — GB10 does not expose peak VRAM through `nvidia-smi`).
Raw medians, ranges and commands: [record 218](docs/cuda_optimization_steps/218-positions-cells-i32-memo.md)
(Qwen3-0.6B rows), [record 219](docs/cuda_optimization_steps/219-q5k-decode-shape-table.md)
(Qwen2.5-7B Q5_K_M row), [record 226](docs/cuda_optimization_steps/226-qwen3-4b-8b-rows.md) (Qwen3-4B/8B
rows), [record 228](docs/cuda_optimization_steps/228-q4k-decode-dense-split-plane.md) (the four
Q4_K_M decode cells), [record 232](docs/cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md)
(the four decode cells it refreshed, superseded for those rows by record 233),
[record 233](docs/cuda_optimization_steps/233-attn-output-pad40-fusion.md)
(its seven-cell window and 7B Q8_0 control recheck),
[record 234](docs/cuda_optimization_steps/234-decode-residual-add-rms-fusion.md)
(the Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M, Qwen2.5-7B Q4_K_M/Q8_0, Qwen3-8B Q8_0 and
Qwen2.5-14B Q4_K_M decode cells, superseding record 233's values for those rows; six of them
refreshed again by record 235),
[record 235](docs/cuda_optimization_steps/235-fusedqkv-mmq-preserve.md)
(the Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M
decode cells, superseding record 234's values for those rows; six of them refreshed again by
record 236 and record 237),
[record 236](docs/cuda_optimization_steps/236-unfused-swiglu-quant.md)
(the Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M
decode cells, superseding record 235's values for those rows; all six refreshed again by
record 237),
[record 237](docs/cuda_optimization_steps/237-attn-split-live-sibling.md)
(the Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M, Qwen3-4B Q4_K_M, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0
and Qwen2.5-14B Q4_K_M decode cells plus a Qwen3-0.6B Q8_0 depth-2048 decode cell, superseding
record 236's values for those rows),
[record 239](docs/cuda_optimization_steps/239-packed-hybrid-regime.md)
(the Qwen3-0.6B Q8_0/Q4_K_M decode cells from this window's f16-KV controls, superseding record
237's values for those rows; six opt-in q8_0-KV cells were measured in the same window) and
[record 216](docs/cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md)
(the other rows and the four Q4_K_M prefill columns); the 0.5B row's empty-KV tg128 number was
refreshed in record 237's window (430.7 tok/s, 1.099× llama), while
[record 221](docs/cuda_optimization_steps/221-hd64-elem-4cell-attention.md) moved the 0.5B row's
**KV-depth-2048** decode step 349.9 → 371.1 tok/s = **1.0606× baseline / 0.9609× llama**; the
previous Qwen3 window is [record 217](docs/cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md);
the #1108 baseline measurements are
[record 215](docs/cuda_optimization_steps/215-small-id-mmvq-shape-table.md), and the prior eight-row windows are
[record 214](docs/cuda_optimization_steps/214-q5-0-decode-mmvq.md) and
[record 209](docs/cuda_optimization_steps/209-decode-mmvq-shape-gates.md), then
[record 204](docs/cuda_optimization_steps/204-qwen3-readme-performance.md), the six-row window
[record 203](docs/cuda_optimization_steps/203-readme-performance-refresh.md).
The 7B Q8_0 `Weights+planes` cell reflects the #1116 consumer-aware plane fix
([record 206](docs/cuda_optimization_steps/206-q80-plane-consumer.md)); its decode throughput is from the
record-237 window.
**Tolerance-class note:** the affected decode rows (Qwen3-0.6B Q8_0/Q4_K_M, Qwen2.5-0.5B Q4_K_M,
Qwen2.5-7B Q5_K_M, and the affected control Qwen2.5-7B Q4_K_M whose Q6_K attn_v moved and which flips
at token 85) exercise the [#1107](https://github.com/yusiwen/minfer/issues/1107) gates and, for the
0.5B Q4_K_M row, the [#1111](https://github.com/yusiwen/minfer/issues/1111) Q5_0 decode MMVQ path and
[#851](https://github.com/yusiwen/minfer/issues/851)'s hd-64 four-cell f16 attention body (an
accumulation-order tolerance class: f16 partial+combine 21.06 → 14.40 µs/layer, 40-step max|Δlogit|
0.4898 vs the baseline body with identical greedy output; [record 221](docs/cuda_optimization_steps/221-hd64-elem-4cell-attention.md)) —
all are q8-activation or attention-reduction tolerance classes: greedy output may differ from the f32
arm on near-ties; no bitwise claim for those rows. The 0.5B `q4_k_m` file is actually a
Q5_0/Q8_0/Q6_K/Q4_K mixture (record 214 §1; only `ffn_down` is a K-quant), not a plain Q4_K file. The #1108 shape table, #1109 mixed-QKV epilogue and
#1135 concat epilogue, #1142 positions/cells memo, #1151 Q4_K decode dense split-plane, #1182
`rms_norm_quant_pad40` one-pass fusion, #1185 attention-output pad40 fusion, #1189 residual-add +
rms fusion, #1190's `Op::FusedQKV` preserve, #1194's unfused-FFN SwiGLU pad40 producer and #1200's
host attention regime are bitwise by construction (their parity gates assert it) and add no new tolerance
class. The four Qwen3-4B/8B rows inherit that picture:
the Q4_K_M rows run the #1109 mixed-quant epilogue on their 18 mixed layers (q8-activation
tolerance class, same as Qwen3-0.6B Q4_K_M; no bitwise claim vs f32) and the #1135 concat
epilogue on their 18 homogeneous layers; the Q8_0 rows run the concat epilogue on all 36 layers. The refreshed Qwen2.5-7B Q5_K_M row adds
[#1110](https://github.com/yusiwen/minfer/issues/1110)'s q5_K v1/v2 **accumulation-order** class on
top (same q8 activations and integer dp4a; kernel-level 1.3–2.1e-7 relative, not bitwise): its
`id = 3584` q5_K tensors now run the v1 sub-block kernel while the homogeneous-layer `ffn_down`
shape (`id = 18944`) stays v2; a 128-token greedy 7B Q5_K_M run is token-identical to the v2 baseline
(max|Δlogit| 0.550). The same switch on Qwen3-0.6B Q5_K_M (secondary target, not in this table)
flips one near-tie at position 160 of a 128-token greedy run (record 219 §4.4). Formal bar
verdicts are in record 209 (three ratio misses and the 0.6B pp2048 formal miss with its
non-reproducing recheck), record 214 (5/5 bars; primary 0.992× llama), record 216 (5/5 bars;
primary 0.987× llama, formal A/B in §4.2), record 217 (Qwen3-0.6B Q8_0 primary miss:
0.972× llama / 1.020× baseline; Q4_K_M gain bar 1.012× passed; controls and identity passed,
formal A/B in §4.2), record 218 (Qwen3-0.6B Q4_K_M gain bar 1.023× passed and 1.020× llama;
Q8_0 primary miss: 0.990× llama / 1.018× baseline; controls and identity passed, formal A/B
in §5) record 219 (10/10 bars: 7B Q5_K_M tg128 43.8 tok/s = 1.0896× baseline / 1.0242× llama,
crossing parity; Qwen3-0.6B Q5_K_M 1.1362× baseline; 14B Q5_K_M 1.0345×; prefill 0.9947× and
controls 0.9998–1.0006×; identity identical; formal A/B in §5) and record 228 (7/7 bars: Qwen3-0.6B
Q4_K_M tg128 382.54 → 397.64 tok/s = 1.0395× baseline / 1.0675× llama; controls 0.9997–1.0133×;
identity identical; zero plane skips; formal A/B in §4) and record 233 (main window 7/8 bars: Qwen3-0.6B Q8_0
tg128 298.51 → 301.40 tok/s = 1.0097× baseline / 1.0285× llama; controls 1.0008–1.0126×; the 7B
Q8_0 control missed its ≥0.995 bar at 0.9859× on an outlier baseline arm and passed a fresh
clean-window recheck at 1.0052×; identity identical; zero plane skips; formal A/B in §4) and record
234 (8/8 bars: Qwen3-0.6B Q8_0 tg128 301.31 → 304.15 tok/s = 1.0094× baseline / 1.0395× llama;
controls 0.9990–1.0256×; `pp512` prefill control 1.0026×; identity identical; zero plane skips;
formal A/B in §4) and record 235 (7/7 pre-registered non-regression floors: Qwen2.5-7B Q8_0 tg128
31.0 → 30.9 tok/s = 0.9977× baseline / 0.9954× llama; controls
1.0005–1.0070×; `pp512` prefill control 1.0041×; identity identical; zero
plane skips; the bar was the launch census — 7B Q8_0 `quantize_q8_0_pad40` 56 → 29/token, 27
fewer launches; formal A/B in §4) and record 236 (7/7 pre-registered non-regression floors: Qwen2.5-7B Q8_0
tg128 30.9 → 31.2 tok/s = 1.0074× baseline / 1.0055× llama; controls
0.9989–1.0069×; `pp512` prefill control 1.0057×; identity identical; zero plane
skips; the bar was the launch census — 7B Q8_0 `quantize_q8_0_pad40` 29 → 1/token, 28 fewer launches,
`swiglu_f32` 952 → 0 replaced by `swiglu_f32_quant_pad40` 952; formal A/B in §4) and record 237 (1.0120×
Qwen3-0.6B Q4_K_M / 1.0091× Qwen3-0.6B Q8_0 primary gain bars and 1.0072× depth-2048 gain bar; controls
0.9956–1.0048×; `pp512` prefill control 0.9956×; identity identical; zero plane skips;
the bar was the launch census — the idle `gqa_attn_split_partial_hybrid` launch is gone (28 fewer
launches/token on the 28-layer models; 36 on 4B, 48 on 14B), incumbent family unchanged; formal A/B
in §4) and record 239 (two refreshed f16-KV control decode cells at 1.0002× / 1.0006× plus six
opt-in q8_0-KV cells: gain bars 1.0070× Qwen3-0.6B Q8_0 tg128, 1.0117× Qwen3-0.6B Q4_K_M tg128 and
1.0081× Qwen3-0.6B Q8_0 depth-2048; 7B Q8_0 1.0052×; controls 1.0002–1.0009×; identity identical;
zero plane skips; the bar was the launch census — the packed `gqa_attn_split_partial_hybrid_q8_0`
family drops 952 → 0 launches/token and the packed 1-warp family is unchanged; formal A/B in §4).

| Model | Prefill pp2048 | vs llama.cpp | Decode tg128 | vs llama.cpp | Weights+planes |
|-------|------------------|--------------|----------------|-----------------|----------------|
| Qwen2.5-0.5B-Instruct Q4_K_M | 31,488 tok/s | 1.129× (llama 27,878) | 430.7 tok/s | 1.099× (llama 391.8) | 0.93 GiB |
| Qwen3-0.6B Q8_0 | 28,411 tok/s | 1.234× (llama 23,019) | 304.9 tok/s | 1.048× (llama 290.8) | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 29,720 tok/s | 1.324× (llama 22,449) | 413.2 tok/s | 1.134× (llama 364.5) | 1.20 GiB |
| Qwen3-4B Q8_0 | 6,122 tok/s | 1.134× (llama 5,397) | 55.5 tok/s | 1.039× (llama 53.4) | 15.91 GiB |
| Qwen3-4B Q4_K_M | 6,305 tok/s | 1.235× (llama 5,105) | 91.2 tok/s | 1.161× (llama 78.6) | 5.89 GiB |
| Qwen2.5-7B-Instruct Q4_K_M | **4,120 tok/s** | **1.196×** (llama 3,445) | **55.4 tok/s** | **1.165×** (llama 47.5) | 11.81 GiB |
| Qwen2.5-7B-Instruct Q5_K_M | 3,697 tok/s | 1.094× (llama 3,380) | **43.8 tok/s** | **1.024×** (llama 42.8) | 8.23 GiB |
| Qwen2.5-7B-Instruct Q4_0 | 4,019 tok/s | 1.055× (llama 3,809) | 58.3 tok/s | 1.062× (llama 54.9) | 5.44 GiB |
| Qwen2.5-7B-Instruct Q8_0 | 4,091 tok/s | 1.092× (llama 3,748) | 31.0 tok/s | 1.007× (llama 30.8) | 24.87 GiB |
| Qwen3-8B Q8_0 | 3,569 tok/s | 1.036× (llama 3,445) | 28.9 tok/s | 0.994× (llama 29.0) | 30.65 GiB |
| Qwen3-8B Q4_K_M | 3,753 tok/s | 1.169× (llama 3,211) | 50.5 tok/s | 1.097× (llama 46.1) | 11.52 GiB |
| Qwen2.5-14B-Instruct Q4_K_M | **2,039 tok/s** | **1.195×** (llama 1,706) | **26.2 tok/s** | **1.089×** (llama 24.1) | 26.34 GiB |

![minfer vs llama.cpp on Qwen2.5 and Qwen3 (NVIDIA GB10): prefill pp2048 is 1.04–1.32× and decode tg128 is 0.99–1.17× across the twelve measured cells; 1.00× is parity](docs/assets/readme-performance.svg)

*Median throughput ÷ llama.cpp (`ca3d5a3e1`) in the same window per row; 1.00× = parity. Absolute tok/s and resident weights+planes are in the table above.*

Prefill is ahead of llama.cpp on every row (**1.036–1.324×**). Decode is ahead on 7B Q4_K_M (**1.165×**, after #1151's Q4_K dense split-plane, #1185's fused attention-output pad40 quantize, #1189's fused residual add, #1190's FusedQKV preserve, #1194's unfused-FFN SwiGLU pad40 producer and #1200's host attention regime), 14B Q4_K_M (**1.089×**, refreshed in record 237 after #1151, #1185, #1189, #1190, #1194 and #1200), 7B Q4_0 (**1.062×**, refreshed in record 237 after #1190, #1194 and #1200), 7B Q5_K_M (**1.024×**, up from 0.951× after #1110's q5_K v1/v2 shape table), Qwen3-0.6B Q4_K_M (**1.134×**, up from 0.844× in record 214 after the #1108 shape table, #1109 mixed-quant QKV epilogue, #1135 concat epilogue, #1142 positions memo, #1151 Q4_K dense split-plane, #1185 attention-output fusion, #1189 residual-add fusion and #1200's host attention regime — record 239's window), Qwen3-0.6B Q8_0 (**1.048×**, up from 0.965× in record 214 and 0.990× in record 218, after #1108/#1109/#1135/#1142/#1151/#1182/#1185/#1189 and #1200 — record 239's window), Qwen3-4B Q4_K_M (**1.161×**, refreshed in record 237 after #1109/#1135/#1142/#1151/#1185/#1189/#1190/#1200), Qwen3-4B Q8_0 (**1.039×**), Qwen3-8B Q4_K_M (**1.097×**) and Qwen2.5-0.5B Q4_K_M (**1.099×**, after #1151, #1185, #1189, #1190, #1194 and #1200); behind on Qwen3-8B Q8_0 (0.994×, refreshed in record 234) alone, with 7B Q8_0 level at 1.007× after record 237's window. The Qwen3 rows (0.6B/4B/8B) exercise Qwen3's per-head Q/K norm and decoupled head geometry; at 0.6B prefill is
1.234× (Q8_0) / 1.324× (Q4_K_M) ahead while decode is 1.048× / 1.134×
(both ahead), and the medium sizes transfer: Qwen3-4B prefill 1.134×/1.235× and decode 1.039×/1.161×, Qwen3-8B prefill 1.036×/1.169× and decode 0.994×/1.097× (Q8_0/Q4_K_M). The earlier
pp3314 protocol measured 7B Q4_K_M at ~3,581 tok/s / 1.080× (the
8.1×-from-441-tok/s r-series campaign, [CUDA_OPTIMIZATION.md](docs/CUDA_OPTIMIZATION.md) §1.1);
long-context decode from that campaign (7B @1.6K 1.052×, 14B @3.3K 0.950×) is in
[record 76](docs/cuda_optimization_steps/76-d4-4-dpl-q6k-final.md) and was not
re-measured here.

Decode runs the dp4a MMVQ family (q4_K/q5_K/q6_K; q4_0/q5_0/q8_0 — Q5_0 via the raw-22B
kernel, r8 one-warp-per-row at `id ≤ 1024` (#1111); q8_0 on p32 split
planes where registered (`id >= 2048`), raw doc-103 MMVQ for the smaller id shapes
admitted by #1107; `MINFER_NO_Q80_P32=1` opt-out; q4_K small-id shapes with enough
rows (`id ≤ 1024`, `od ≥ 2048`) take a half-warp-per-row kernel, and the q6_K
dense-split-plane one-row launch uses a shape-table block size (64 threads at
`id ≤ 1024`, 128 at `id ≤ 3072`) — both bitwise-equal to the one-row baseline
(#1108, `MINFER_NO_SMALL_ID_MMVQ=1` opt-out)) + split-KV attention + fused-QKV kernels;
#1109 folds Qwen3's 14 mixed-quant QKV layers (q4_K q/k + q6_K v) into one
`attn_norm_rope_store_f32` epilogue per layer — per-head Q/K norm, no-bias RoPE and K/V store, 9 → 4
QKV-spine launches/layer, full decode census 633 → 549 launches/token, bit-identical to the unfused
chain; since #1135 the homogeneous concat arm folds the same tail into that epilogue for f32/f16 KV
and preserves the pre-norm `MmqCache` plane (concat layers 5 → 2 launches; Qwen3-0.6B decode census
Q8_0 563 → 479, Q4_K_M 549 → 507 launches/token), while its packed q8_0 KV arm keeps the
two-norm + packed-store chain; #1142 memoizes each I32 input's f32-bits→int32 conversion per
execution window (per-input scratch; 84 → 4 launches/token; Qwen3-0.6B decode census Q8_0 479 → 399
and Q4_K_M 507 → 427 launches/token), bitwise; #1110 routes q5_K decode by shape — v1 sub-block
kernel for partial tails and full super-blocks `id ≤ 8192` (all 7B `id = 3584` shapes and every
Qwen3 Q5_K_M shape), v2 above (the 7B homogeneous-layer `ffn_down` `id = 18944` stays v2),
accumulation-order tolerance class. Since #1151, Q4_K decode weights with `id % 256 == 0` read a
dense split-plane sibling (`[qs][sc]` per row, 32-byte aligned; one `LDG.E.ENL2.256` + one `uint4`
header load per 64-element pair; half-warp `r8_dpl` at `id ≤ 1024`, one-row `v2_dpl` above), bitwise
against the raw kernels and built on the measured GB10 tier only (`MINFER_Q4K_DPL=0` drops it; the
plane is in `Weights+planes`). Since #1182 the decode `rms_norm_quant_pad40` epilogue writes `y` and
quantizes its pad40 plane in one pass at a hidden-size block width (bitwise; Qwen3-0.6B Q8_0 keeps
57 launches/token, family 154.6 → 106.9 µs/token). Since #1185 `gqa_attn_split_combine` also
writes the attention-output pad40 plane when the following `attn_output` MatMul is a pad40
decode-MMVQ consumer with `hd % 32 == 0` (bitwise; Qwen3-0.6B Q8_0 decode census 13,566 → 12,614
launches per 34 forwards — 28 fewer launches/token — and combine + quantize 98.4 → 69.2 µs/token;
`MINFER_NO_DECODE_A_FUSE=1` keeps the unfused chain). `MINFER_MMQ=0` restores the legacy f16 path; `MINFER_NO_Q40_MMVQ=1` /
`MINFER_NO_Q50_MMVQ=1` / `MINFER_NO_Q80_MMVQ=1` revert the legacy-quant decode
paths. The optional weight
planes are pre-expansion/scale copies with a raw fallback and a budget gate —
per-class sizes and opt-outs are in [MEMORY-POLICY-DESIGN.md §1.1](docs/MEMORY-POLICY-DESIGN.md);
`MINFER_MMQ_Q6K_EXP=0` drops the q6_K `W_exp`/`W_dsc` planes,
`MINFER_MMQ_Q4K_DSC=0` drops the q4_K `W_dsc` plane and `MINFER_Q4K_DPL=0` drops the GB10-only
q4_K decode dense split-plane. Q8_0's weights+planes totals
(24.87 GiB for 7B after #1116, 1.86 GiB for Qwen3-0.6B) are mostly their p32 + pad48 planes;
the 7B total excludes the embedding-only `token_embd` planes that #1116 no longer builds.
Speculative decoding (0.5B draft, adaptive depth; campaign records
[94](docs/cuda_optimization_steps/94-greedy-identity-and-d8-crossing.md),
[101](docs/cuda_optimization_steps/101-steady-state-method.md),
[104](docs/cuda_optimization_steps/104-q80-p32-split-plane.md)) measured
35.9/44.8 tok/s on 14B (prose/code) and 79.0 tok/s on 7B Q8_0; it is not part of
this refresh. Dispatch gates resolve from a cc-keyed device-tier table
(`MINFER_DEVICE_TIER=<key>` forces a row for soak testing; docs 105–106).
The `nt == 1` MMVQ shape floors are per type — Q8_0 `id ≥ 256`, Q5_0 `id ≥ 256` with the r8
one-warp-per-row geometry at `id ≤ 1024` (#1111), Q5_K/Q6_K `od·id ≥ 100k`, Q4_K tier-resolved
(GB10 256; other tiers keep 2048) — while `nt 2–8` keeps its own floors; the #1108 shape table
adds Q4_K's half-warp row-per-warp kernel at `id ≤ 1024 && od ≥ 2048` and 64/128-thread Q6_K
dense-split-plane launches at `id ≤ 1024`/`3072` (`MINFER_NO_SMALL_ID_MMVQ=1` opt-out); the #1110
q5_K table selects v1 for partial tails and `id ≤ 8192`, v2 above (`MINFER_MMVQ_V1=1` still forces
v1 where `mmvq_v2` applies); see
records [209](docs/cuda_optimization_steps/209-decode-mmvq-shape-gates.md),
[214](docs/cuda_optimization_steps/214-q5-0-decode-mmvq.md) and
[215](docs/cuda_optimization_steps/215-small-id-mmvq-shape-table.md) and
[216](docs/cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) and
[219](docs/cuda_optimization_steps/219-q5k-decode-shape-table.md).
Decode analysis, principles and open fronts: [CUDA decode campaign](docs/CUDA-DECODE-CAMPAIGN.md).

**Metal — Apple M4 Pro (2026-08-21, compute-graph path):**

| Model | Prefill (pp499) | Decode (greedy) |
|-------|-----------------|-----------------|
| Qwen2.5-0.5B Q4_K_M | ~4460 tok/s | ~268 tok/s |
| Qwen2.5-0.5B Q4_0 | ~4775 tok/s | ~321 tok/s |
| Qwen2.5-1.5B Q4_K_M | ~1750 tok/s | ~153 tok/s |
| Qwen2.5-7B Q4_K_M | ~430 tok/s (pp31 ~250) | ~48 tok/s |

CPU (AVX2) reference: Qwen2-0.5B on i7-1260P ~27 tok/s prefill / ~21 tok/s
decode.

Metal prefill uses simdgroup GEMMs for every quant type (dispatched for
`nt ≥ 2 && (od ≥ 2048 || nt ≥ 9)`); decode uses fused QKV/FFN matmuls + a
KV-parallel split attention. See
**[`docs/METAL_OPTIMIZATIONS.md`](docs/METAL_OPTIMIZATIONS.md)**.

Decode optimizations on both GPU backends: CUDA Graph capture/replay (single
launch per decode step), full-layer GPU offload with zero-copy buffers,
on-GPU activation quantization (f32 → Q8_0), fused decode QKV/FFN chains,
flash attention with online softmax, and f16 KV cache for 7B-class models.

## Build

Requirements: **Rust** (edition 2021); a Nix flake devShell (`nix develop`) is
available. Typical builds:

```bash
cargo build --release                             # CPU + Metal (macOS)
cargo build --release --features cuda             # + CUDA backend (NVIDIA GPU)
cargo build --release --features cuda,cuda_static # CUDA with statically-linked cudart
cargo build --release --features debug_dump       # + per-node debug dumps
```

The full build reference — Metal `.metallib` precompilation, CUDA nvcc/host-
compiler auto-detection (`MINFER_CUDA_CCBIN`), GPU-arch coverage (sm_70…sm_121,
CUDA 12.8 vs 13 notes), and cudart linking details — lives in
**[`docs/BUILD.md`](docs/BUILD.md)**.

## Use as a library

The inference engine is the library crate `minfer`; the binary, the HTTP server and the
visualizer are the separate `crates/minfer-cli` package, which depends on it (ADR-0082).

```toml
[dependencies]
# Not on crates.io yet: depend on a checkout until the first publish.
minfer = { path = "../minfer", default-features = false }
```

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

Beyond a chat turn, the facade also carries what a host needs to drive it:

- `Session::complete(tokens, …)` — a **raw continuation**: it prefills only the tokens you pass (no
  template render, no history entry) and reports them in `TurnOutcome::prefill_tokens`, which is what
  makes a long prompt feedable in pieces.
- `TurnParams.cancel` / `GenerateParams.cancel` (a `CancelToken`, `minfer::cancel`) — a caller-side
  stop for a turn or a single-shot run, checked **between tokens** and never inside a forward pass;
  the outcome reports `cancelled`.
- `Engine::load_from_bytes(bytes)` — a model the host already holds, loaded without a temp file and
  without copying the buffer (every weight stays a range of it).

The task-ordered guide — features, the three loaders, sessions, cancellation, concurrency, the
single-shot path and the advanced tier — is
[`docs/LIBRARY-USAGE.md`](docs/LIBRARY-USAGE.md). The contracts and limits behind it are in
[`docs/CRATE-API-DESIGN.md`](docs/CRATE-API-DESIGN.md): §Sessions, §Failures, and §Ownership and
lifetime; the bytes loader's decision record is
[ADR-0081](docs/adr/0081-a-tensor-s-bytes-are-a-backing-handle-plus-a-range.md).

`examples/embed.rs` is this program, compiled by CI. The public tiers (`engine` facade,
`advanced` primitives, `config`) and their stability promise are in
[`docs/CRATE-API-DESIGN.md`](docs/CRATE-API-DESIGN.md); the decision behind them
is [ADR-0079](docs/adr/0079-the-engine-is-a-crate-with-two-api-tiers.md).
`default-features = false` builds the engine without the Metal backend;
`cargo build --release` still produces the full binary.

## Usage

Examples use the built binary (`cargo build --release` first — see
[Build](#build)); `cargo run --release -- …` works identically.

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

The full CLI reference — model formats (local / `hf:` / `ollama:` / cached
names), all ten subcommands (`info`, `list`, `download`, `viz`, `serve`, `bench`,
`specverify`, `convert`, `quantize`, `split`), every
sampling and conversation option — lives in
**[`docs/USAGE.md`](docs/USAGE.md)**.

## License

MIT
