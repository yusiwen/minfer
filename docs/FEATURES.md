# Features

The [README](https://github.com/yusiwen/minfer) lists these features briefly;
this page explains them and links to the design docs. For current benchmark
results, see [PERFORMANCE.md](./PERFORMANCE.md).

## Inference Core

### Declarative compute graph

Inference builds a `ComputeGraph` (a pure intermediate representation) before it
runs. The scheduler assigns backends, applies fusions, allocates buffers and
executes it. The design is inspired by llama.cpp's `ggml_cgraph` and backend
scheduler. Graph reuse is params-only: a decode step skips reconstruction when
the build parameters are unchanged, and backend assignment is per operation. The
full design is in [COMPUTE-GRAPH-DESIGN.md](./COMPUTE-GRAPH-DESIGN.md).

### Interactive graph visualization (`viz/`)

The visualizer is a zero-dependency browser page for the compute graph.
`minfer viz <model>` serves the page and live inference over server-sent events
(SSE) from one process; the page shows per-node tensor stats and heatmaps and the
top five logits. `--dump-graph-json` exports a graph, and `MINFER_TRACE` exports
real per-node traces. See the
[viz README](https://github.com/yusiwen/minfer/tree/master/viz) for the full user
guide.

### GGUF loader

The loader parses GGUF v3 files (metadata plus quantized tensors), including
split multi-part files. Weights are **memory-mapped and shared zero-copy with the
GPU**.

### Self-contained BPE tokenizer

The tokenizer is loaded directly from GGUF metadata and does not depend on
tiktoken. `tokenizer.ggml.pre` selects the pre-tokenization rule. The accepted
values, their aliases, and the reference implementation for each are listed in
[CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md](./CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md)
§3.1: `qwen2`/`deepseek-r1-qwen`, `qwen35`, the `llama-bpe` group,
`smaug-bpe`/`dbrx`, and the GPT-2-regex group including `jina-v1-en`, `lfm2`,
`gemma4` and `whitespace`. The splitters are hand-written.

`tokenizer.ggml.model` selects the tokenizer engine:

- `gpt2` — byte-level BPE (byte-pair encoding).
- `llama` — SentencePiece: score-driven, with `▁` escaping and `<0xXX>` byte
  fallback.
- `bert` — WordPiece: greedy longest match over `▁`-prefixed words, with BERT's
  normalizer.
- `t5` — unigram: the file's precompiled charsmap and a score-weighted Viterbi
  pass.
- `gemma4` — BPE over raw UTF-8 with a newline-run rule and `<0xXX>` byte
  fallback.
- `rwkv` — a greedy longest match over decoded vocabulary bytes.
- `plamo2` — a backward DP (dynamic programming) over the file's own scores.
- `hybriddna` — the gpt2 engine plus a DNA k-mer block.
- `none`/`no_vocab` — a vocabulary-less file whose text-to-id and id-to-text
  paths are named refusals.

Everything else is refused by name, because the `regex` crate has no lookahead.
The load is also refused for any of these:

- an unknown or missing pre-tokenization rule;
- an empty merge table;
- an unimplemented tokenizer engine;
- an incomplete byte vocabulary.

Special tokens are matched as single IDs before BPE. The set comes from what the
file declares: `tokenizer.ggml.token_type` values 2/3/4, plus every ID named by a
declared role. It never comes from the shape of a token name (ADR-0043). That is
why special-token templates such as DeepSeek-R1's `<｜User｜>`/`<think>` tokenize
exactly like llama.cpp. An unmatched piece falls back byte by byte instead of
silently emitting ID 0.

The input normalizer follows the pre-tokenization rule: NFC (Unicode
normalization form C) for `qwen2`/`qwen35` (so decomposed text tokenizes like its
composed form), and none for `llama-bpe`. Each family's `tokenizer.json` declares
this; llama.cpp applies none for byte-level BPE (a recorded divergence for the
Qwen families, ADR-0042/ADR-0044). Token IDs are checked byte-for-byte against
transformers and llama.cpp using the fixtures in `tests/fixtures/tokenizer/`.

## Backends

### CPU — AVX2 / NEON+SDOT

The CPU backend has AVX2 (x86) and NEON+SDOT (Arm, inline assembly, Apple
Silicon) SIMD (single instruction, multiple data) kernels for all eight
quantized dot products, plus a persistent row-parallel thread pool
(`-t`/`--threads`). On x86, AVX2 covers **Q4_0, Q8_0 and the three K-quants**;
Q4_1, Q5_0 and Q5_1 use the scalar reference there. Qwen3-4B CPU decode runs at
~52–58 tok/s on an M4 Pro, against 1.1 before the pool.

### GPU — Metal (Apple Silicon, feature-gated `metal`, on by default)

Metal uses a single fused flash-attention kernel for decode and prefill,
simdgroup matrix multiplication (GEMM) prefill for every quant type,
SIMD-parallel RMSNorm, and float4-vectorized kernels. The `.metallib` is
precompiled at build time, so shaders are not compiled on every run, and a
7B-class model automatically uses an f16 KV cache. See
[METAL_OPTIMIZATIONS.md](./METAL_OPTIMIZATIONS.md).

### GPU — CUDA (NVIDIA, feature-gated `--features cuda`)

CUDA is opt-in: build with `--features cuda`. In CUDA builds the int8 tensor-core
quantized matrix-multiplication path (MMQ) is the default. To opt out, set a gate to
`"0"`; setting `MINFER_MMQ=0` restores the legacy f16 path. Current results and
their window history are in [PERFORMANCE.md](./PERFORMANCE.md). The full
optimization history is in [CUDA_OPTIMIZATION.md](./CUDA_OPTIMIZATION.md) and the
[optimization records](./cuda_optimization_steps/index.md).

- **Int8 GEMMs.** Raw-nibble int8 matrix multiplies (GEMMs) using
  `mma.m16n8k32` for q4_K and q6_K have producer-fused activation quantization:
  RMSNorm and SwiGLU emit the transposed q8 plane directly, skipping intermediate
  writes. Weight-expansion planes (`W_exp`/`W_dsc`) are built at registration
  time and staged with `cp.async`. Flash attention keeps its softmax in registers
  (2.43× kernel).
- **CUDA Graphs.** Repeated prefills of the same length are captured and replayed
  as a CUDA Graph. Decode uses the MMVQ weight-streaming path.
- **Memory and speed knobs.** Optional weight planes are pre-expansion or scale
  copies of weights, with a raw fallback, admitted under the #1038 budget. Their
  classes, sizes, defaults and opt-outs are in
  [MEMORY-POLICY-DESIGN.md §1.1](./MEMORY-POLICY-DESIGN.md).
  `MINFER_MMQ_Q6K_EXP=0` drops the q6_K `W_exp`/`W_dsc` planes, and
  `MINFER_MMQ_Q4K_DSC=0` drops the q4_K `W_dsc` plane. Current weights+planes
  totals are in [record 216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md),
  with the 7B Q8_0 total updated by
  [record 206](./cuda_optimization_steps/206-q80-plane-consumer.md).
- **Device tiers.** The CUDA banner reports the resolved device tier:
  `CUDA: device tier <name> (<provenance>, mmq <bool>)`. The tier comes from a
  table keyed by compute capability (cc): GB10 is measured, consumer GPUs are
  adopted from llama.cpp, and unknown devices get GENERIC. Dispatch gates (MMQ
  prefill availability, future batch caps) read that tier. On foreign devices the
  shared-memory/VRAM feasibility checks fall back to slower but correct paths.
  `MINFER_DEVICE_TIER=<key>` forces a row for soak testing.

## Model Support

### Qwen2 / Qwen3 architectures

The Qwen2/Qwen3 implementations use GQA (grouped-query attention), SwiGLU
feed-forward layers, RoPE (rotary position embeddings, NeoX style) and RMSNorm.
Qwen3 adds a head dimension independent of the hidden size and per-head Q/K
RMSNorm (`attn_q_norm`/`attn_k_norm`, `Op::QkNorm`). Supported models include
Qwen2.5 0.5B/7B, Qwen3 0.6B/4B, and DeepSeek-R1-Distill-Qwen-1.5B; see the matrix
in [AGENTS.md](https://github.com/yusiwen/minfer/blob/master/AGENTS.md).

## User-Facing

### Model download

Models can be downloaded from the Hugging Face Hub or the Ollama registry with
resume support, and cached model names resolve to their files.

### Multi-turn conversation CLI (`--cnv`)

The session keeps an append-only KV cache and renders the chat template
incrementally: each turn prefills only the new message, while the whole
conversation stays in the cache. It supports in-session commands such as `/clear`
and `/regen`, handles context overflow automatically, and can save sessions with
`--session`.

On overflow, the dropped turn's KV rows are removed in place and the tail is
re-based and re-roped (Phase C / C2), so the turn prefills its own delta instead
of the retained history. On the 0.5B probe, an overflowing turn prefilled 14
tokens instead of 185. `MINFER_NO_CONTEXT_SHIFT=1` restores the exact
drop-and-re-render path. Plan:
[CLI-CONVERSATION-PLAN.md](./CLI-CONVERSATION-PLAN.md).

### OpenAI-compatible HTTP server (`serve`)

`serve` exposes an OpenAI-compatible HTTP API:

- `/v1/chat/completions` (streaming and non-streaming), `/v1/models`, `/health`
  and `/metrics`.
- `/metrics` is a Prometheus text snapshot of request counts, queue depth, live
  KV-cache and arena occupancy, and per-operation seconds when `MINFER_OP_TIMING`
  is on.

The server is multi-slot. With `MINFER_BATCH=0` it serves queued requests
serially.

- A request that finds every slot busy on the batched path waits in a bounded
  queue (`MINFER_QUEUE_MAX`, default 64) and is served when a slot frees
  ([#150](https://github.com/yusiwen/minfer/issues/150),
  [ADR-0059](./adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md)).
  Only the queue bound (`503 the queue is full`, `minfer_jobs_dropped_total` +1)
  and a drain refuse a request.
- Every accepted-then-failed request is visible as
  `minfer_requests_failed_total{class="…"}`
  ([#157](https://github.com/yusiwen/minfer/issues/157)).
- A decode step whose forward fails answers every run in that batch with
  `500 server_error`, clears their cached prefix and frees the slots
  ([#151](https://github.com/yusiwen/minfer/issues/151)). A deterministic failure
  therefore cannot spin the worker on the same forward.
- A run the worker keeps stepping around is answered after a counted
  `RUN_STALL_STEP_LIMIT` (64) work units without progress, and its slot is freed
  while the worker carries on
  ([#198](https://github.com/yusiwen/minfer/issues/198)).
- A worker wedged inside a step ends itself after a counted `STALL_STEP_LIMIT` (64)
  consecutive no-progress steps. It answers every live and queued request once
  with `500 server_error` and publishes `minfer_worker_stalled_total`, instead of
  spinning at 100% CPU
  ([#196](https://github.com/yusiwen/minfer/issues/196)).
- SIGINT/SIGTERM drain is bounded by `MINFER_DRAIN_MS`. During the drain,
  queued-but-unadmitted jobs get `503` rather than being abandoned.

Plan: [OPENAI-CHAT-API-PLAN.md](./OPENAI-CHAT-API-PLAN.md); F8 record:
[ARCHITECTURE-EXECUTION-PLAN.md](./ARCHITECTURE-EXECUTION-PLAN.md).

### Chat templates (F7)

The model's own `tokenizer.chat_template` is rendered by minijinja plus a
Python-`str`-method hook. Published Qwen2.5/Qwen3 templates render as published,
including Qwen3's `<think>`-block split and re-emission. Reference renderings for
every supported model live in `tests/fixtures/chat/` (transformers 5.17.0,
generated from each model's `tokenizer_config.json`), and a rendered prompt must
equal them byte for byte.

A template the engine cannot render is a **loud refusal naming the construct and
the template line**. It is checked at load, so the CLI exits and the server
refuses to start. The generic ChatML renderer applies only to a GGUF with no
template at all; every path, including the single-turn CLI, renders the
template. `--chat-template <FILE>` replaces the GGUF's template on the CLI,
`serve` and `viz`, and is validated at startup on the same terms. `strftime_now`
is available over a fixed directive subset with time injected through one clock,
so a template that depends on the clock takes the full re-render path instead of
an incremental delta. Design and the accepted and refused construct sets:
[CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md](./CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md).

### Constrained decoding — grammar and JSON Schema (F2)

A GBNF-style grammar or a JSON Schema is compiled **once per request** into a
pushdown automaton. The sampler then masks logits inside the single sampler
pipeline, so decoding cannot leave the accepted language.

- GBNF subset: rules, string literals, character classes with negation, `.`,
  grouping, alternation, `*`/`+`/`?`, repetition ranges `{m}`/`{m,}`/`{m,n}`, and
  `#` comments.
- JSON Schema subset: `type` (string or array), `enum`, `const`, object
  `properties`/`required`/`additionalProperties`, array
  `items`/`prefixItems`/`minItems`/`maxItems`, strings, integer bounds (inclusive
  and exclusive), numbers, booleans, null, `anyOf`/`oneOf`, and `$defs` + local
  `$ref` (recursive schemas work).
- Anything outside the subset is a **loud refusal** naming the construct (CLI
  startup error or HTTP `400`) — never a silent guess. The catalogues are in
  [GRAMMAR-DESIGN.md](./GRAMMAR-DESIGN.md).

Token advancement is byte-level correct. A token can be one byte of a multi-byte
character and is handled correctly; a token that a rule only partially accepts
is rejected with its longest accepted prefix named. End-of-generation is legal
only at a complete state, and "no token is allowed" stops with a printed reason
instead of emitting an arbitrary token.

The feature is available on the CLI through
`--grammar`/`--grammar-str`/`--json-schema`/`--json-schema-str`, and on the server
through `response_format` (`json_object` / `json_schema`) plus a `grammar`
extension field. The mask is cached per automaton state, computed with a
DFA-style transition memo, and filtered by a first-codepoint token index when the
automaton's frontier is narrow. On 2026-10-14, this took 49.5 ms for the 13 new
states of a JSON response on a 151,936-token vocabulary, down from 90.4 ms; a
JSON string body still walks every token.

### Performance benchmark (`bench`)

`minfer bench <model>` runs llama-bench-style prefill (`pp<P>`) and decode
(`tg<T>`) throughput tests on the active backend. It reports the mean ± standard
deviation over repetitions after an untimed warmup; each repetition starts from
an empty KV context without reloading the model. Output is a Markdown, CSV or
JSON table.

### GGUF tooling — convert / quantize / split (F6)

`minfer convert <hf-dir> out.gguf` produces a GGUF v3 file from a Hugging Face
Qwen2 checkpoint. It writes the metadata the strict tokenizer/template loader
requires: `tokenizer.ggml.model`/`pre`, the 256 byte tokens, merges, special IDs
and `tokenizer.chat_template`.

`minfer quantize in.gguf out.gguf --type …` re-encodes weights to
q4_0/q4_1/q5_0/q5_1/q8_0, the K-quants q4_K/q5_K/q6_K, the mixtures
q4_K_M/q5_K_M (all per-tensor byte-identical to `llama-quantize` on the same
source), or f16/f32.

`minfer split in.gguf dir --max-size N` writes `split.no`/`split.count` parts.
The loader merges them back into one tensor index.

Unsupported architectures, tensor names, dtypes and quant targets are refused by
name. A converted f16 GGUF loads and runs, and f16 (and bf16) weights run on CPU,
CUDA and Metal; the per-device detail is
[SUPPORT-MATRIX.md](./SUPPORT-MATRIX.md) ("f16 and bf16 weights"). See
[GGUF-TOOLING.md](./GGUF-TOOLING.md).

## Philosophy

There is no external machine learning framework. The engine is pure Rust, with
minimal runtime dependencies: `rand`, `regex`, `half`, `serde`, `serde_json` and
`minijinja`. `axum` and `tokio` are used only by the HTTP server. Attention,
RMSNorm, RoPE, SiLU, Softmax and every quantized dot product are hand-written.
