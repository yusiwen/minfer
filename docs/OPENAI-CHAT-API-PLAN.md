# OpenAI-Compatible Chat API Plan

**Status:** Design Document  
**Date:** 2025-08-20  
**Architecture:** Plan B — Multi-slot + Serial Execution  

> **Revision 2 (sampling + architecture alignment, 2026-08-22).** This revision corrects stale assumptions
> against minfer's current graph architecture and expands the MVP sampling scope:
>
> - **KV cache lives in the graph allocator, not `src/cache.rs`.** The graph path (`Qwen2Graph::forward`)
>   ignores the legacy `KVCache` argument entirely — KV is a pair of persistent regions per layer inside
>   a **process-global `Mutex<GraphCache>`** (`src/models/qwen2/graph.rs`, `graph_cache()`). Multi-slot
>   therefore requires refactoring `forward()` to take a **slot-scoped `&mut GraphCache`** plus an explicit
>   `n_ctx` (currently hardcoded to `hparams.max_seq_len`). "Each slot owns an independent `KVCache`" is
>   wrong as written. (The ignored argument and the `src/cache.rs` type were deleted in
>   [#252](https://github.com/yusiwen/minfer/issues/252); the slot-scoped `GraphCache` is what the
>   server uses.)
> - **Sampling is expanded to full MVP parity with llama.cpp**: `frequency_penalty` / `presence_penalty`
>   (per-vocab penalty pass, shared with the existing repeat penalty), `stop` strings (text-level matching
>   with UTF-8-safe incremental decoding), and `top_k` / `repeat_penalty` passthrough. These were listed as
>   request fields but had no implementation path in rev 1.
> - **Defaults now match llama.cpp** (`max_tokens` = no limit, `temperature` 0.8, `top_p` 0.95, `top_k` 40,
>   `repeat_penalty` 1.1, random seed default) instead of rev 1's `max_tokens: 16` / `temperature: 1.0`.
> - **Busy slots are queued (deferred), never rejected with 503** — matching llama.cpp's unbounded task
>   queue; the rev-1 error table contradicted its own lifecycle section. *(Rev 2's intent; the shipped
>   policy bounds the queue at `MINFER_QUEUE_MAX` and refuses only there and during a drain —
>   [#150](https://github.com/yusiwen/minfer/issues/150)/[ADR-0059](./adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md).
>   See §"Slot Lifecycle" for the current contract.)*
>
> **Revision 3 (2026-08-22) — Phase 0 implemented.** Architecture prerequisites are done, each with
> tests (green; the two failures noted in later revisions were fixed in rev 7):
> - `Tokenizer::decode_bytes(&[u32]) -> Vec<u8>` + `complete_utf8_prefix_len` (no lossy conversion;
>   unit tests incl. a CJK char split across tokens).
> - `Qwen2Graph::forward_cached(model, tokens, positions, n_out, n_ctx, &mut GraphCache)` — the
>   process-global `graph_cache()` is now only a thin CLI wrapper; `forward()` delegates to it.
>   Positions are bounds-checked against `n_ctx` (panic instead of KV-region overflow). New
>   `ModelDef::forward_graph_cached` trait method (Qwen2 implements it).
> - Test `forward_cached_isolates_kv_between_caches`: two caches interleaved stay bit-identical,
>   smaller `n_ctx` gives identical prefill logits, out-of-range positions are rejected.
>
> **Revision 4 (2026-08-22) — Phase 1 implemented (sampler + CLI).** Full penalty/stop support with
> unit tests and real-model CLI smoke tests:
> - `sampler::apply_penalties(logits, prev_tokens, repeat, freq, presence)` — one merged pass with
>   llama.cpp `llama_sampler_init_penalties` semantics (freq/presence subtracted, then repeat ÷/×);
>   identical to the old repeat-only pass when freq/presence are 0 (tested).
> - `sampler::sample_with_penalties` (chain: penalties → top-k → top-p → temperature); `sample` kept
>   as a repeat-only wrapper.
> - `sampler::recent_window(tokens, 64)` — penalty-window helper (prompt-tail seeding).
> - `sampler::match_stop_suffix(buf, stops) -> Option<usize>` — byte-wise suffix match, longest stop
>   wins, empty stops ignored, multi-byte stops split across tokens handled (tested).
> - CLI (`crates/minfer-cli/src/main.rs`): `--frequency-penalty`, `--presence-penalty`, repeatable `--stop <STR>`;
>   generation output is byte-level (`decode_bytes`), so split multi-byte chars no longer produce
>   U+FFFD (smoke-tested with Chinese text); stop strings truncate the emitted text (smoke-tested:
>   `--stop " is"` stops and removes the stop string).
>
> **Revision 5 (2026-08-22) — Phases 2-6 implemented (HTTP server).** The OpenAI-compatible server is
> complete and smoke-tested end-to-end against the cached Qwen2.5-0.5B model:
> - Dependencies: `axum` 0.7, `tokio` (rt-multi-thread/macros/sync/net), `tokio-stream`, `tower-http`
>   (CORS), `uuid` (v4), `futures-util`; `ModelDef` is now `Send + Sync` (model moves into the worker).
> - `crates/minfer-cli/src/server/`: `types.rs` (request/response types, llama.cpp-matching defaults, role/content
>   validation, `ApiError` with numeric `code`), `slot.rs` (per-slot `GraphCache` + `n_ctx_slot`
>   division), `chat.rs` (serial worker loop: prefill → decode with penalties/stop/UTF-8-safe emit,
>   `StreamEvent` backpressure over per-request channels), `mod.rs` (axum router + handlers).
> - Endpoints: `POST /v1/chat/completions` (stream + non-stream), `GET /v1/models`, `GET /health`;
>   CLI flag `--server [--port] [--n-ctx] [--n-slots]`.
> - Stop detection now runs on the **full** generated byte stream (not just un-emitted bytes) — the
>   rev-4 CLI/server loops missed stop strings split across tokens (e.g. `" 3"` as `" "`+`"3"`); both
>   were fixed and re-verified (llama.cpp checks the whole text the same way).
> - Smoke-tested with curl: non-streaming JSON shape, SSE role→content→finish→`[DONE]`, stop-string
>   truncation, concurrent requests (serialized by the worker), context overflow → 400
>   `exceed_context_size_error`, unknown role → 400 `invalid_request_error`.
> - `cargo test`: 117 passed at the time; the 2 remaining failures were later root-caused and fixed
>   (rev 7) — the suite is fully green.
>
> **Revision 6 (2026-08-22) — Metal test concurrency fix.** The intermittently failing
> `metal_matmul_q8_matches_cpu` test was chased to a GPU-level race:
> - **Root cause:** parallel test threads submitting to the same `MTLCommandQueue` can make the GPU
>   intermittently drop kernel writes — `kernel_q8_0_f32_matmul_multi` lost whole threadgroup rows
>   (two adjacent output rows stayed 0; max diff ~40, not float noise) while the command buffer still
>   reported `Completed`. The trigger was the heavy `prefill_gemm_throughput_profile` test (50-kernel
>   batches, up to ~700 MB of buffers per case) running concurrently. Reproduced deterministically as
>   q8 + prefill_gemm; bisected to that pair; GEMM-disabled still flaky (1/3); a delayed re-read of the
>   buffer returned identical values (not a CPU read-cache issue).
> - **Fix (test-only):** `crate::metal::metal_test_lock()` — a global poison-tolerant Mutex guard that
>   every Metal-touching test takes, serializing GPU submission across tests. Product code is
>   single-worker serial and never submits concurrently, so it is unaffected.
> - **Verification:** metal group 3/3 green (was 1/3), full suite 117 passed twice, integration tests
>   (`tests/*.rs`, which build their own device/queue) unaffected.
>
> **Revision 7 (2026-08-22) — the two "pre-existing" failures are fixed; the suite is fully green.**
> - `metal_matmul_q4_matches_reference` was a **real test-code bug**, not an environment issue: the
>   Q4_0 quantizer used an `i8` intermediate (`(v/d).round() as i8 + 8`), which overflows (127+8 >
>   i8::MAX) whenever a weight row's amax approaches 1 (d = amax/127) — debug builds panicked, release
>   builds silently wrapped to garbage-but-self-consistent weights. Fixed with an `i32` intermediate;
>   the Metal-vs-reference comparison now actually runs and passes.
> - `attn_parallel_realdata_correctness` panicked on missing fixture files (`/tmp/dp3` layer-0 dumps
>   from a debug_dump run); it now skips cleanly when absent, like the other fixture-dependent tests.
> - `cargo test`: **119 passed, 0 failed** (twice), plus 11 integration tests — no skips needed.
>
> **Revision 8 (2026-08-22) — realdata attention fixtures restored.** The `attn_parallel_realdata_correctness`
> test was previously skipping because its layer-0 q/k/v dump files came from the **deleted** layer_gpu
> dump path (removed in the Phase 6 graph refactor, commit `e54070c`). Restored with a one-time
> generator instead of the old path:
> - `#[test] #[ignore] gen_layer0_realdata_dump` in `src/metal/` runs a real 35-token prefill on the
>   cached Qwen2.5-0.5B q4_0 through the current **graph** path (embedding → rms_norm → q/k/v matmul,
>   pre-RoPE, token-major) and writes
>   `$MINFER_TEST_DUMP` (default `/tmp/dp3`) `/minfer_gpu_dump_layer0_b{q,k,v}.f32`.
>   Run once: `cargo test --bin minfer gen_layer0_realdata_dump -- --ignored`.
> - With the fixtures present, `attn_parallel_realdata_correctness` now **really runs** (GPU kernel vs
>   CPU reference, `maxerr < 0.1`) instead of skipping. Suite stays 119 passed / 0 failed / 1 ignored.

---

## Table of Contents

1. [Overview](#overview)
2. [Current State](#current-state)
3. [Target Architecture](#target-architecture)
4. [Alignment with llama.cpp](#alignment-with-llamacpp)
5. [Data Structures](#data-structures)
6. [API Endpoints](#api-endpoints)
7. [Chat Template Handling](#chat-template-handling)
8. [Streaming (SSE)](#streaming-sse)
9. [Slot Management](#slot-management)
10. [Error Handling](#error-handling)
11. [Implementation Plan](#implementation-plan)
12. [Testing Strategy](#testing-strategy)

---

## Overview

### Goal

Add an OpenAI-compatible HTTP server to minfer, so existing tools and applications that use the OpenAI API format can integrate with it.

### Scope (MVP)

- `POST /v1/chat/completions` — Chat completions endpoint
- `GET /v1/models` — List available models
- `GET /health` — Health check
- Multi-slot support with serial execution (Plan B)
- Streaming and non-streaming responses
- **Full sampling parameter support**: `temperature`, `top_k`, `top_p`, `repeat_penalty`,
  `frequency_penalty`, `presence_penalty`, `seed` (see [Sampling Parameters](#sampling-parameters))
- **Stop-string termination**: `stop` (string or array of strings) with text-level matching and
  UTF-8-safe incremental decoding

### Non-Goals (MVP)

- Tool/function calling
- JSON schema constrained output
- Embeddings endpoint
- Multi-model routing
- Batch processing
- Multimodal message content (content arrays): such requests are rejected with a clear 400 instead
  of a serde parse error

---

## Current State

### Existing Components (Reusable)

| Component | Location | Status |
|-----------|----------|--------|
| Chat template rendering | `src/template.rs` | `render_messages` (multi-message + ChatML fallback) — **done (rev 5)** |
| ChatML formatting | `src/template.rs` | Ready (multi-message) |
| Model inference | `src/models/qwen2/graph.rs` | Ready; `forward_cached` (per-slot cache + explicit n_ctx) |
| Sampler | `src/sampler.rs` | `apply_penalties`, `recent_window`, `match_stop_suffix`, `SamplerConfig` pipeline — done (rev 4) |
| Tokenizer | `src/tokenizer.rs` | `decode_bytes` + `complete_utf8_prefix_len` + `bos_text` |
| KV Cache | Graph allocator persistent regions; per-slot via `forward_cached` | Ready |
| **HTTP server** | `crates/minfer-cli/src/server/` (types/slot/chat/mod) | **done (rev 5)** — axum + tokio worker |
| **Request parser** | `crates/minfer-cli/src/server/types.rs` | **done (rev 5)** |
| **Response formatter** | `crates/minfer-cli/src/server/types.rs` | **done (rev 5)** |
| **Session manager** | `crates/minfer-cli/src/server/slot.rs` + `chat::worker_loop` | **done (rev 5)** |
| **Streaming (SSE)** | `crates/minfer-cli/src/server/mod.rs` | **done (rev 5)** |
| **Error handler** | `crates/minfer-cli/src/server/types.rs` (ApiError) | **done (rev 5)** |

All rows in the rev-4 "Missing Components" table are now implemented; the remaining gaps are
explicitly deferred post-MVP items (context shift and multi-model routing). Prompt caching and the
f16 KV cache have shipped since (see the rows below and the 2026-09-15 update).

### Missing Components

All MVP components are implemented (rev 5). Deferred to post-MVP (documented in the plan where they
touch behavior):

| Item | Notes |
|------|-------|
| KV context shift | llama.cpp's default overflow handling; MVP rejects with 400 `exceed_context_size_error` (§Error Handling) |
| ~~Prompt caching / KV reuse across requests~~ | shipped: slots keep their KV between requests and a shared-prefix matcher reuses another slot's rows (C8a copy, C8b read-in-place, [#41](https://github.com/yusiwen/minfer/issues/41)); a live share pins its donor's run (ADR-0083) |
| SSE `stream_options.include_usage` | OpenAI extension, not in MVP scope |
| Multimodal content arrays / embeddings | Non-goals (MVP) |
| ~~Tool-call extraction~~ | shipped ([#614](https://github.com/yusiwen/minfer/issues/614), [#699](https://github.com/yusiwen/minfer/issues/699), [#708](https://github.com/yusiwen/minfer/issues/708), [#709](https://github.com/yusiwen/minfer/issues/709), [#710](https://github.com/yusiwen/minfer/issues/710), [#715](https://github.com/yusiwen/minfer/issues/715), [#718](https://github.com/yusiwen/minfer/issues/718)): a call in the model's own format (Qwen `<tool_call>`, Mistral Nemo `[TOOL_CALLS] [{…}]`, Ministral 3 `[TOOL_CALLS]name[ARGS]{…}`, Llama 3.1 `<|python_tag|>{"name":…, "parameters":…}`, Qwen3.5's XML body parsed with serialized-JSON arguments, Gemma 4's lenient `call:…{…}` body) becomes `message.tool_calls` (`finish_reason: "tool_calls"`), and `tool_choice: "required"`/a forced function are enforced by a grammar over the same format row and the selected tool's `parameters` schema (ADR-0066/ADR-0068/ADR-0069/ADR-0070; Qwen3.5's XML row has its own flat-scalar grammar, ADR-0071; Gemma 4's lenient row has its own dialect grammar, ADR-0073) |

> **Update (2026-09-15):** the f16 KV cache, listed as deferred in rev 5, has
> since shipped — `MINFER_CACHE_TYPE=f16` with auto-selection for 7B-class
> models (`src/metal/policy.rs`). It is no longer a post-MVP item. See
> `docs/ARCHITECTURE-ROADMAP.md` §2.4/§2.7 for what remains open around the KV
> cache (quantized KV, prefix reuse, sequence addressing).

---

## Target Architecture

```
+-------------------------------------------------------------+
|                        HTTP Layer                           |
|                  (axum + tokio runtime)                     |
+-------------------------------------------------------------+
|  POST /v1/chat/completions  |  GET /v1/models  |  /health  |
+-------------------------------------------------------------+
|                     Request Parser                          |
|         (JSON -> ChatCompletionRequest struct)              |
+-------------------------------------------------------------+
|                   Chat Template Engine                      |
|        (messages array -> formatted prompt string)          |
+-------------------------------------------------------------+
|                     Session Manager                         |
|              (Slot pool + request routing)                  |
+-----------------+-----------------+------------------------+
|    Slot 0       |    Slot 1       |         Slot N         |
|   GraphCache    |   GraphCache    |        GraphCache      |
|   (graph + KV   |   (graph + KV   |    (graph + KV regions,|
|    regions,     |    regions,     |     n_ctx_slot each)   |
|    n_ctx_slot)  |    n_ctx_slot)  |                        |
|   state=Idle    |   state=Busy    |        state=Idle      |
+-----------------+-----------------+------------------------+
|                   Shared Model Layer                        |
|        (weight tensors — Arc/Cow-shared, tokenizer)         |
+-------------------------------------------------------------+
```

Key correction vs. rev 1: **each slot owns a `GraphCache`** (one graph + one allocator + its own
persistent KV regions). The compute graph is *not* shared: `GraphParams` includes `n_tokens`/`gtype`,
so a prefill for a different prompt length rebuilds the graph anyway, and the KV regions live inside
the allocator, which is per-cache. What is shared across slots is the **weight data** (`Tensor.data` is
`Cow<'static, [u8]>` borrowing the GGUF blob, and Metal weights live in the global `MpsState` registry),
plus the tokenizer and the chat template.

---

## Alignment with llama.cpp

### Request/Response Format

llama.cpp's `oaicompat_chat_params_parse` (in `tools/server/server-common.cpp`, function name, not line
numbers — the file was restructured) defines the request format. Our parser must accept:

**Required fields:**
- `messages` (array of objects with `role` and `content`)

**Optional fields (MVP):**
- `model` (string, ignored if single model)
- `stream` (boolean, default: false)
- `max_tokens` (integer, default: **-1 = no limit**; generate until EOS, a stop string, or the slot's
  context fills — matches llama.cpp `n_predict` default `-1` in `common/common.h`)
- `temperature` (float, default: **0.8** — llama.cpp / minfer CLI default, *not* the OpenAI 1.0)
- `top_k` (integer, default: **40**)
- `top_p` (float, default: **0.95** — llama.cpp / minfer CLI default)
- `repeat_penalty` (float, default: **1.1**; 1.0 disables)
- `frequency_penalty` (float, default: 0.0)
- `presence_penalty` (float, default: 0.0)
- `stop` (string or array of strings; also accepts `stop_sequences`, Anthropic alias)
- `seed` (integer; **default: random** — `LLAMA_DEFAULT_SEED` semantics, *not* the CLI's `42`)

> The service-side defaults deliberately match llama.cpp / the minfer CLI (`0.8` / `0.95`) rather than
> the OpenAI spec (`1.0` / `1.0`) so server and CLI behavior are consistent. This is a documented
> divergence from OpenAI; clients that care should pass explicit values.

**Non-goals (MVP):**
- `response_format` (json_schema mode)
- `logprobs` / `top_logprobs`
- `reasoning_effort`
- `n` (multiple choices), `logit_bias`, `user`
- multimodal `content` arrays (reject with 400)

`tools` / `tool_choice` are no longer on this list: the prompt side shipped in #597/#613, and the
output side — extraction and the `tool_choice` constraint — in #614 and #699 (§Tool Calling).

**Unknown fields** are ignored silently, but the fields above must be parsed. llama.cpp passes through
extra sampling keys (e.g. `min_p`), and a silent drop of a known field (e.g. `top_k`) would diverge from
llama.cpp behavior without any warning.

### Sampling Parameters

llama.cpp implements all penalties in one sampler (`llama_sampler_init_penalties`, applied before
top-k). minfer's `sampler.rs` implements the combined pass as `apply_penalties` (rev 4) over the
same recent-token window (`repeat_last_n = 64`, matching llama.cpp and the minfer CLI):

```
for each distinct token t in the last 64 tokens, with count(t) occurrences:
    logits[t] -= count(t) * frequency_penalty                      # if frequency_penalty != 0
    logits[t] -= presence_penalty                                  # once, if count(t) > 0 and presence_penalty != 0
    logits[t] = logits[t] <= 0 ? logits[t] * repeat_penalty        # repeat penalty (existing behavior)
                             : logits[t] / repeat_penalty          # if repeat_penalty != 1.0
```

Sampler chain order stays: penalties → top-k → top-p → temperature (llama.cpp order). A single merged
penalty pass avoids two scans of the 64-token window. Cost is bounded by the window: count distinct
tokens in the last 64 once (HashMap, O(64)), then apply per distinct token — the same cost class as
llama.cpp's penalties sampler (no full-vocab scan needed).

### Tool Calling (#597, #614, #699)

The **prompt side** is implemented (ADR-0058), and so is the **output side**: extracting a call and
constraining `tool_choice` (#614, ADR-0063), with the per-family syntax in a format table (#699,
ADR-0066). This section is the wire contract.

Request fields:

| Field | Shape | Behaviour |
|---|---|---|
| `tools` | OpenAI's array, e.g. `[{"type":"function","function":{"name":…,"parameters":{…}}}]` | every entry must be an object with `type == "function"` and a non-empty `function.name`; anything else is a 400 naming the index. The array is **not** re-typed: unknown keys (`strict`, a vendor extension) and the client's key order reach the prompt through the template's `| tojson` |
| `tool_choice` | absent / `"auto"` | the definitions are rendered |
| | `"none"` | rendered **without** them; extraction still runs, because the parser does not depend on `tools` having been sent |
| | `"required"`, `{"type":"function","function":{"name":…}}` | enforced by a grammar on the model's own call format; a template the table does not recognise, or a recognised row with no grammar shape, is a named 400 |
| an empty `tools: []` | 400 | "no tools" is the absence of the field |

Rendering rules (all gated):

- `| tojson` is CPython's `json.dumps(..., ensure_ascii=False)`: `", "`/`": "` separators, no HTML
  escaping, `indent` honoured, other keywords refused by name.
- Key order survives `serde_json`'s and minijinja's sorted maps (`template::ToolJson` +
  minijinja's `preserve_order`); `serde_json`'s `preserve_order` is deliberately off (the
  JSON-Schema grammar compiler reads a schema's map order).
- A template that renders the **same bytes** with and without `tools` — or the no-template ChatML
  fallback, which has no tool format — is a 400 naming the cause, never a silently tools-free
  prompt.

A request message is the client's own JSON (#613): an assistant turn's `tool_calls` renders
through the template's replay branch, key order is preserved, and a template that would drop the
call is a `400` (`tool calls not rendered`) rather than a `200` with the call missing.

A completion's call block becomes `choices[].message.tool_calls` with `finish_reason: "tool_calls"`.
The JSON rows carry the arguments as the model wrote them: Qwen3.5 serializes its XML values and
Gemma 4 its lenient body, and a `call_…` id is synthesised. `tool_choice: "required"` / a forced
function are enforced by a grammar on the same format row and the selected tool's `parameters` schema
(ADR-0070). The rows are Qwen2/Qwen3
(`<tool_call>{"name":…, "arguments":…}`), Mistral Nemo/Magistral
(`[TOOL_CALLS] [{"name":…, "arguments":…}, …]`), Ministral 3 (`[TOOL_CALLS]name[ARGS]{…}`: the
name is the anchor text, the JSON value after `[ARGS]` is the arguments), Llama 3.1
(`<|python_tag|>{"name":…, "parameters":…}`, an optional `;` between calls), Qwen3.5
(`<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`, XML grammar over a
flat scalar schema; its arguments are serialized to JSON strings) and Gemma 4
(`<|tool_call>call:…{…}<tool_call|>`, lenient JSON, with a dialect grammar). A template the table
does not recognise, `grammar`/`response_format` conflicts, a forced name outside `tools`, and a
tool schema the grammar compiler cannot express are named 400s
(#614/#699/#708/#709/#710/#713/#715/#718,
ADR-0063/ADR-0066/ADR-0067/ADR-0068/ADR-0069/ADR-0070/ADR-0071/ADR-0073). All six format rows can
be constrained; the remaining work is not another format row.

### Stop Strings

`stop` is implemented: rev 4 added it to the CLI (`--stop`, `src/engine/generate.rs`) and rev 5 to
the server (`crates/minfer-cli/src/server/chat.rs`). llama.cpp converts `stop` into `antiprompt`
entries checked at the **text level** after each token (`tools/server/server-task.cpp`), truncating
the emitted text at the stop string and reporting `stopping_word` in the response. The generation
loop implements the same steps:

1. A **byte buffer** of generated text (post byte-level detokenization), per request run.
2. After each sampled token, append its bytes and check whether the buffer ends with any stop string
   (byte-wise suffix match, so multi-byte stop strings split across tokens still match).
3. On match: truncate the buffer at the stop string, set `finish_reason = "stop"`, stop generating.
   In streaming mode the truncation must happen **before** emitting the chunk — see
   [Streaming (SSE)](#streaming-sse) for the incomplete-UTF-8 buffering that makes this safe.

### Response Format

Non-streaming response (llama.cpp: `server-task.cpp`, oaicompat response builder):

```json
{
  "id": "chatcmpl-<random>",
  "object": "chat.completion",
  "created": <unix_timestamp>,
  "model": "<model_name>",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "<generated_text>"
      },
      "finish_reason": "stop" | "length"
    }
  ],
  "usage": {
    "prompt_tokens": <n>,
    "completion_tokens": <n>,
    "total_tokens": <n>
  }
}
```

Streaming response (llama.cpp: `server-stream.cpp`, chunk builder):

```json
{
  "id": "chatcmpl-<random>",
  "object": "chat.completion.chunk",
  "created": <unix_timestamp>,
  "model": "<model_name>",
  "choices": [
    {
      "index": 0,
      "delta": {
        "role": "assistant" | null,
        "content": "<text_chunk>" | null
      },
      "finish_reason": null | "stop" | "length"
    }
  ]
}
```

### Chat Template Handling

llama.cpp applies templates via `common_chat_templates_apply` (`common/chat.h`). Our implementation:

1. Parse messages from request
2. Load Jinja template from GGUF metadata (`tokenizer.chat_template`)
3. Render template with messages array
4. Tokenize rendered prompt

**Implemented (rev 5):** `render_messages` accepts the full message list, and the ChatML fallback
(`fallback_chatml_messages`) formats every message's role and content. A template that cannot be
rendered is refused; the ChatML fallback is used only for a GGUF with no template. See
[Chat Template Handling](#chat-template-handling) below.

### SSE Format

llama.cpp's SSE formatting (`tools/server/server-common.cpp`, `format_server_sse`-style helpers):

```
data: {"id":"chatcmpl-xxx",...}\n\n
data: {"id":"chatcmpl-xxx",...}\n\n
data: [DONE]\n\n
```

Key points:
- Each JSON object prefixed with `data: `
- Each message ends with `\n\n`
- Final terminator: `data: [DONE]\n\n`
- llama.cpp buffers **incomplete UTF-8 sequences** across tokens (`format_incomplete_utf8`) so a
  multi-byte character split across two tokens never produces `U+FFFD` replacement chars. minfer
  implements the same pair — `Tokenizer::decode_bytes` plus `complete_utf8_prefix_len` (rev 3) — and
  the server uses them (see [Streaming (SSE)](#streaming-sse)).

### Slot Management

llama.cpp's slot system (`tools/server/server-context.cpp`, `llama_server_context::launch_slot_with_task`):
- Single `llama_context` shared across all slots; KV cache partitioned by sequence id (`seq_id`)
- Tasks are **deferred in an unbounded queue** while all slots are busy — never rejected with 503
- Context overflow triggers **KV context shift** (retain `n_keep`, roll the cache) by default; erroring
  only when shift is disabled or impossible
- Serial execution (one decode call per update cycle)

Our implementation:
- Single model instance with shared weight data and tokenizer
- **Each slot owns a `GraphCache`** in the serial path (`Slot.cache`, passed into
  `ModelDef::forward_graph_cached`), while the batched engine keeps one `GraphCache` with a reserved
  sequence row per slot and calls `ModelDef::forward_batch`; the legacy `KVCache` type in
  `src/cache.rs` was deleted in [#252](https://github.com/yusiwen/minfer/issues/252) (rev 1's "each
  slot has an independent `KVCache`" referred to that unused type)
- Explicit `n_ctx` parameter: `forward_graph_cached` sizes the KV regions from its `n_ctx` argument,
  and `n_ctx_slot` is the slot's share (see [Slot Management](#slot-management))
- Batched execution is the default on CUDA and Metal; the serial worker (`MINFER_BATCH=0`, and the
  CPU default) serves one request at a time (see §Concurrency Model)

---

## Data Structures

### Rust Types

> **Update (#613):** the request's `messages` is now `Vec<template::ToolJson>` — the client's own
> objects, carried verbatim — and the `ChatMessage` struct below no longer exists. This block is
> the original MVP design; the live contract is §Tool Calling and
> `docs/CHAT-TEMPLATE-AND-TOKENIZER-DESIGN.md` §2.8.

```rust
// === Request Types ===

#[derive(Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<ChatMessage>,
    model: Option<String>,
    stream: Option<bool>,
    max_tokens: Option<i64>,        // default -1 = no limit (llama.cpp n_predict)
    temperature: Option<f32>,       // default 0.8 (llama.cpp / minfer CLI)
    top_k: Option<u32>,             // default 40
    top_p: Option<f32>,             // default 0.95
    repeat_penalty: Option<f32>,    // default 1.1
    frequency_penalty: Option<f32>, // default 0.0
    presence_penalty: Option<f32>,  // default 0.0
    stop: Option<StopCondition>,    // string | array; also accept "stop_sequences" alias
    seed: Option<u64>,              // default: random (NOT the CLI's 42)
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,            // validate: "system" | "user" | "assistant" | "tool" | "developer" -> else 400
    content: Option<String>, // null allowed (assistant prefill / tool-call turn)
    // NOTE: OpenAI also permits `content` as an array of parts (multimodal).
    // MVP: reject arrays with a clear 400 (see Non-Goals) instead of a serde error.
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopCondition {
    String(String),
    Array(Vec<String>),
}

// === Sampling Parameters (resolved once per request, applied per token) ===

struct SamplingParams {
    temp: f32,               // 0.8 default; < 1e-6 => greedy
    top_k: usize,            // 40
    top_p: f32,              // 0.95
    repeat_penalty: f32,     // 1.1
    frequency_penalty: f32,  // 0.0
    presence_penalty: f32,   // 0.0
    seed: u64,               // random by default; per-slot StdRng
    stop_strings: Vec<String>, // from `stop` / `stop_sequences`
    max_tokens: i64,         // -1 = no limit
}
```

> **Defaults note:** `SamplingParams` carries the *resolved* defaults from the table above, not `Option`s.
> `max_tokens = -1` means "generate until EOS, a stop string, or the slot context fills" — never a small
> magic default like 16, which would truncate every client that omits the field.

```rust
// === Response Types ===

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: String,         // "chat.completion"
    created: i64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
}

#[derive(Serialize)]
struct Choice {
    index: u32,
    message: ResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct ResponseMessage {
    role: String,
    content: Option<String>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

// === Streaming Types ===

#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: String,         // "chat.completion.chunk"
    created: i64,
    model: String,
    choices: Vec<ChunkChoice>,
}

#[derive(Serialize)]
struct ChunkChoice {
    index: u32,
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct Delta {
    role: Option<String>,
    content: Option<String>,
}

// === Slot Types ===

struct Slot {
    id: usize,
    state: SlotState,
    cache: GraphCache,          // per-slot graph + allocator + KV regions (NOT src/cache.rs)
    n_ctx_slot: usize,          // initial per-slot share (n_ctx / n_slots); the batched
                                // engine may repartition it — see the note in "Context Size
                                // Allocation" below
    current_pos: usize,         // == n tokens stored in KV since the last reset
    generated_tokens: Vec<u32>,
    rng: StdRng,                // seeded from `seed`; random (time/entropy) when the request omits it
    prev_tokens: Vec<u32>,      // repetition-penalty window; MUST be seeded with the prompt tail
                                // (last 64 prompt tokens) at prefill — the CLI does this in main.rs
    n_predict_max: i64,         // -1 = until EOS / stop string / context full
    stop_strings: Vec<Vec<u8>>, // byte-encoded stop strings for suffix matching
    pending_bytes: Vec<u8>,     // generated bytes not yet emitted (stop detection + UTF-8 buffering)
    incomplete_utf8: Vec<u8>,   // trailing bytes of a split multi-byte char, held until completion
}

#[derive(PartialEq)]
enum SlotState {
    Idle,
    Processing,
}

// === Error Types ===

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
    code: u16, // numeric HTTP status — matches llama.cpp's format_error_response.
               // NOTE: OpenAI's spec uses a *string* code (e.g. "context_length_exceeded");
               // we deliberately follow llama.cpp. Revisit only if a client depends on it.
}
```

---

## API Endpoints

### POST /v1/chat/completions

**Request:**
```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  "model": "qwen2.5-0.5b",
  "temperature": 0.7,
  "top_k": 40,
  "top_p": 0.9,
  "repeat_penalty": 1.1,
  "frequency_penalty": 0.3,
  "presence_penalty": 0.2,
  "stop": ["\n\n", "User:"],
  "max_tokens": 100
}
```

**Non-streaming Response:**
```json
{
  "id": "chatcmpl-a1b2c3d4",
  "object": "chat.completion",
  "created": 1724150000,
  "model": "qwen2.5-0.5b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 8,
    "total_tokens": 18
  }
}
```

**Streaming Response:**
```
data: {"id":"chatcmpl-a1b2c3d4","object":"chat.completion.chunk","created":1724150000,"model":"qwen2.5-0.5b","choices":[{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}]}

data: {"id":"chatcmpl-a1b2c3d4","object":"chat.completion.chunk","created":1724150000,"model":"qwen2.5-0.5b","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-a1b2c3d4","object":"chat.completion.chunk","created":1724150000,"model":"qwen2.5-0.5b","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}

data: {"id":"chatcmpl-a1b2c3d4","object":"chat.completion.chunk","created":1724150000,"model":"qwen2.5-0.5b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

```

### GET /v1/models

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen2.5-0.5b",
      "object": "model",
      "created": 1724150000,
      "owned_by": "minfer"
    }
  ]
}
```

### GET /health

**Response:**
```json
{
  "status": "ok"
}
```

---

## Chat Template Handling

### Current Implementation

`src/template.rs` renders a template from the full message list.

Signatures:
- `render_messages(template, messages, add_generation_prompt, bos_token) -> Result<String, TemplateError>` — takes `(role, content)` pairs.
- `render_messages_opt_with_tools_raw(template, messages, tools, add_generation_prompt, bos_token) -> Result<String, TemplateError>` — the server path; `messages` are the client's own `ToolJson` objects, and `template = None` selects the ChatML fallback.
- `render_template(template, user_input, add_generation_prompt, bos_token)` — the single-turn CLI wrapper over `render_messages`.

A template that cannot be rendered is refused rather than replaced: the server validates it at
startup and refuses to serve, and a render failure is a 400. The ChatML fallback
(`fallback_chatml_messages`) is used only for a GGUF with no `tokenizer.chat_template`.

### Input Validation

Validation happens in the request parser (`crates/minfer-cli/src/server/types.rs`) before rendering
(returns 400 `invalid_request_error` on failure):
- `role` must be one of `system | user | assistant | tool | developer`; unknown roles would otherwise
  flow into the template/ChatML fallback and produce garbage.
- `content` must be a string or null; array (multimodal) content is rejected with a clear 400.

### Template Rendering Flow

1. Parse the request into validated message objects (the client's own JSON, `ToolJson`)
2. Load the template from GGUF metadata (`tokenizer.chat_template`) at startup
3. Render with the message array
4. Render via minijinja. `tools` is `none` when the request supplies none (transformers'
   `tools=None`, so `{% if tools %}` and `tools is defined` behave as jinja2 defines them); a
   request that does supply them passes the array through verbatim — see §Tool Calling
5. A GGUF with no template uses the ChatML fallback and announces it; a render failure is a 400,
   never a fallback

Minor: the template is recompiled per request today (`Environment::new()` per call). That is fine for
MVP, but the server may cache one compiled `Environment` per model to skip recompilation.

### ChatML Fallback

The fallback `fallback_chatml_messages` iterates over **all** messages and formats each as:

```
<|im_start|>{role}
{content}<|im_end|>
```

Then it appends `<|im_start|>assistant\n` if `add_generation_prompt` is true. A null content (an
assistant tool-call turn) emits the role marker only.

---

## Streaming (SSE)

### SSE Format Specification

Each streaming chunk follows this format:

```
data: {json_object}\n\n
```

The final message is:

```
data: [DONE]\n\n
```

### First Chunk

The first chunk must include `"delta": {"role": "assistant"}` with null content.

### Content Chunks

Subsequent chunks include `"delta": {"content": "<text>"}` with no role.

### Final Chunk

The final chunk has `"finish_reason": "stop"` (EOS or stop string) or `"length"` (max_tokens or
context full) and empty delta.

### Implementation Notes

- Use axum's SSE response type or manual streaming
- Each chunk is a ChatCompletionChunk serialized to JSON
- Prefix each with "data: " and suffix with "\n\n"
- Send "data: [DONE]\n\n" at stream end
- **Threading:** inference is synchronous and serial; run it on a dedicated worker thread (one per
  server, matching Plan B) and push tokens into a per-request `mpsc` channel that the axum handler
  streams from. Do not run inference inline in async handlers; a single worker keeps MPS command-buffer
  submission on one consistent thread and gives natural backpressure. The slot-scoped `GraphCache` lock
  must be held for the **entire** prefill + decode sequence of a request — never released between
  steps, or an interleaved request clobbers the KV regions.

### UTF-8-Safe Incremental Decoding

llama.cpp avoids `String::from_utf8_lossy` turning an incomplete multi-byte sequence (a token carrying
the first 1–2 bytes of a CJK character) into `U+FFFD` with `format_incomplete_utf8` (holds trailing bytes
until the character completes). Minfer implements the same pair (rev 3):

1. `Tokenizer::decode_bytes(&[u32]) -> Vec<u8>` (byte-level, no lossy conversion) and
   `complete_utf8_prefix_len` in `src/tokenizer.rs`.
2. The server accumulates the run's generated bytes and emits only the complete-UTF-8 prefix of the
   un-emitted bytes; trailing incomplete bytes are held back (`crates/minfer-cli/src/server/chat.rs`).
3. At the end of the stream, a still-incomplete trailing sequence is dropped (never decoded to
   `U+FFFD`) and the server logs a warning.

### Stop-String Truncation in Streaming

Stop detection runs on the **full** generated byte stream after each token (rev 5), not on un-emitted
bytes only, so a stop string split across tokens is still caught:

- Keep the run's generated bytes and an `emitted` count.
- After each token: append bytes → byte-wise suffix match against every `stop_strings` entry.
- If matched: stop generation, emit the bytes up to the stop string that were not already sent, then
  `{"delta": {}, "finish_reason": "stop"}` and `[DONE]`. Bytes already sent for a stop string split
  across tokens stay in the client's buffer, as in llama.cpp.
- If not matched: emit the complete-UTF-8 prefix of the un-emitted bytes (trailing incomplete bytes are
  held back).

---

## Slot Management

### Slot Structure

Each slot contains (see the `Slot` struct in [Data Structures](#data-structures)):
- id: unique slot identifier
- state: Idle or Processing
- cache: a **`GraphCache`** (graph + allocator + persistent KV regions) — *not* the legacy `KVCache`
  from `src/cache.rs`, which the graph path ignored (and which was deleted in
  [#252](https://github.com/yusiwen/minfer/issues/252))
- n_ctx_slot: per-slot context budget
- current_pos: current generation position (number of tokens stored in KV since the last reset)
- generated_tokens: list of generated token IDs
- rng: independent StdRng, seeded from the request's `seed` (random when omitted)
- prev_tokens: repetition-penalty window, **seeded with the last 64 prompt tokens at prefill** (the CLI
  does this in `crates/minfer-cli/src/main.rs`; without it the first 64 generated tokens escape the penalty)
- n_predict_max: max tokens to generate (-1 = no limit)
- stop_strings / pending_bytes / incomplete_utf8: stop matching + UTF-8 buffering state
  (see [Streaming (SSE)](#streaming-sse))

### Slot Lifecycle

1. Request arrives -> find idle slot
2. If no idle slot -> **wait**, up to `MINFER_QUEUE_MAX` (default 64) jobs. The batched
   worker admits one job per idle slot, oldest first, and keeps the rest in its queue; a
   job that finds the queue full is answered `503` (`ApiError::unavailable("the queue is
   full")`, an SSE error frame on the streaming transport, `minfer_jobs_dropped_total`
   +1, `minfer_requests_failed_total{class="unavailable_error"}` +1) and a drain answers
   everything still queued the same way (`"server is draining"`). This is the pre-E2
   plan's *defer the task in the request queue*, now with a bound — the decision, the
   rejected alternatives and the cost are [ADR-0059](./adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md)
   ([#150](https://github.com/yusiwen/minfer/issues/150)). Before that, #121 made the
   refusal visible and the batched path did not defer. The serial path
   (`MINFER_BATCH=0`) waits in the channel instead, one job at a time.
3. Assign task to slot -> state becomes Processing; seed `prev_tokens` from the prompt tail
4. Run prefill on the slot's KV regions (positions 0..nt); if prompt length exceeds the slot's
   remaining context, see [Context Overflow Handling](#context-overflow-handling)
5. Autoregressive generation loop (penalties → top-k → top-p → temperature; stop-string / EOS /
   max_tokens / context-full termination). A **decode forward that fails** is answered, not
   retried: every run whose row was in that one weight pass gets exactly one `StreamEvent::Err`
   (`500 server_error`) through its own stream. Its `cached_tokens` are cleared and its slot is
   freed ([#151](https://github.com/yusiwen/minfer/issues/151)); a run whose row was not in the
   failed batch is left alone. The failure is not retried, because the reachable classes are
   deterministic (a kernel invariant, an activation-budget refusal, a KV format mismatch, a
   caught panic) and a panic may have left the shared arena half-written. A worker wedged
   *inside* a step — one that keeps leaving the engine busy without advancing
   `BatchEngine::work_units`, the case a failed forward cannot explain — ends itself after a
   counted `STALL_STEP_LIMIT` (64) consecutive such steps. Every live run and every
   queued-but-unadmitted job then gets exactly one `500 the worker stalled`, and
   `minfer_worker_stalled_total` moves ([#196](https://github.com/yusiwen/minfer/issues/196)).
   The sibling case — the worker keeps advancing `work_units` while a **run** never completes —
   is bounded per run: a run with no attributable progress (a row written for it, or a token it
   committed) for `RUN_STALL_STEP_LIMIT` (64) work units gets exactly one
   `500 the run made no progress` and its slot is freed, while the worker carries on with the
   queue. A **queued** job has no run, so waiting is never mistaken for stalling
   ([#198](https://github.com/yusiwen/minfer/issues/198)).
6. On completion -> state becomes Idle, KV regions and sampling state are reset for the next request
7. Return response -> slot available for next request

### Model Sharing

The **weight data** (GGUF-backed tensors, `Cow<'static, [u8]>` — plus Metal weights in the global
`MpsState`), the **tokenizer**, and the **chat template** are shared across all slots. The **compute
graph and its allocator are per-slot**. Rev 1 said "compute graph shared", which was wrong: the KV
regions live inside the allocator, and `GraphParams` includes `n_tokens`/`gtype`, so a per-request
prefill rebuilds the graph anyway.

### Context Size Allocation

> **Shipped state (2026-09-21).** The batched engine no longer treats the per-slot share as a
> hard bound. It still starts from `n_ctx / n_slots`, but the partition is **elastic**: a request
> that needs more than its share reclaims capacity from idle slots (releasing their cached
> prefixes) and the planner moves whatever runs are in the way, in either direction. The HTTP
> request bound is therefore the **whole arena**, and `n_ctx_slot` remains (a) the initial share
> and (b) the real bound of the serial path, whose graph region is that size. See
> `ARCHITECTURE-EXECUTION-PLAN.md` §5 (C7, C7b) and issue #41 for the sharing step that follows.
>
> The design below is the original plan and is kept as the record of it.

Total context (n_ctx) is divided equally among slots:
- n_ctx_slot = n_ctx / n_slots
- Each slot's `GraphCache` builds its KV regions sized for **n_ctx_slot** (KV element count =
  `n_kv_embd * n_ctx_slot` per layer)

The original plan's prerequisite: `Qwen2Graph::forward` hardcoded
`cparams.n_ctx = hparams.max_seq_len` (`src/models/qwen2/graph.rs`), and the per-slot `n_ctx` had to
become a parameter; `forward_graph_cached` now takes `n_ctx` and sizes its KV regions from it (rev 3).

Memory note: the KV element type is selectable and **auto-selects f16 for
7B-class models** (`n_layers * n_kv_embd >= 8192`; `MINFER_CACHE_TYPE`
overrides — `src/metal/policy.rs`), so the earlier "always f32" figures no
longer apply. For Qwen2.5-7B at n_ctx 4096 the cache is ~230 MB/slot at f16
(~460 MB if forced to f32). Sizing n_ctx_slot remains the main lever; q8_0 KV is
available as an explicit opt-in (`MINFER_CACHE_TYPE=q8_0`), and the auto policy never selects it.

### Concurrency Model

- Requests arrive concurrently on the HTTP side (axum) and are handed to one worker thread
  through the job channel; the worker owns the model and every slot's state.
- The **batched** worker (the default when batching is available) admits one job per idle slot,
  oldest first, and queues the rest up to `MINFER_QUEUE_MAX` (default 64). A request beyond the
  bound, and one still queued when a drain starts, is answered `503` — see §"Slot Lifecycle".
  One step is one batched forward over every ready slot (E2), and liveness is bounded both per
  run (`RUN_STALL_STEP_LIMIT`) and per worker step (`STALL_STEP_LIMIT`).
- The **serial** worker (`MINFER_BATCH=0`) serves one request at a time; its queue is the
  channel itself, and the handler's `send().await` is the backpressure.
- Queueing and slot assignment both happen on the worker thread, so neither needs a mutex.

---

## Error Handling

### Error Response Format

All errors follow OpenAI's error format:

```json
{
  "error": {
    "message": "Error description",
    "type": "error_type",
    "code": 400
  }
}
```

### Error Types

| Scenario | HTTP Status | Error Type |
|----------|-------------|------------|
| Missing messages field | 400 | invalid_request_error |
| Invalid message format (role, content array) | 400 | invalid_request_error |
| Context length exceeded | 400 | exceed_context_size_error (llama.cpp's dedicated type; OpenAI uses the string code `context_length_exceeded`) |
| Model not loaded | 503 | unavailable_error |
| Internal server error | 500 | server_error |
| A decode step's forward fails (kernel invariant, activation budget, KV format, panic) | 500 | server_error — answered to every run whose row was in the failed batch ([#151](https://github.com/yusiwen/minfer/issues/151)); the step failure is not the saturation refusal, so it is never a 503 |
| A run makes no progress for `RUN_STALL_STEP_LIMIT` (64) work units | 500 | server_error — that run is answered once and its slot freed; the worker keeps serving ([#198](https://github.com/yusiwen/minfer/issues/198)) |

**Note:** both paths **wait** when every slot is busy — the batched one in the worker's
bounded queue (`MINFER_QUEUE_MAX`, default 64; a job beyond it is `503 unavailable_error`
`"the queue is full"`, and a drain answers what it will not run —
[#150](https://github.com/yusiwen/minfer/issues/150),
[ADR-0059](./adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md)),
the serial one in the job channel. This differs from llama.cpp's **unbounded** task queue in
one respect only: the depth is a documented bound, so the refusal is reachable and nameable
instead of a client waiting indefinitely. An accepted request answered with an error is
counted as `minfer_requests_failed_total{class="…"}`
([#157](https://github.com/yusiwen/minfer/issues/157)).

### Context Overflow Handling

Before running inference, check whether the prompt tokens exceed the slot's remaining context:
- remaining = n_ctx_slot - current_pos
- If prompt_tokens > remaining, return 400 with an overflow error.

This deliberately diverges from llama.cpp, whose default behavior is **KV context shift** (retain the
first `n_keep` tokens, roll the cache forward, continue) with an error only when shifting is disabled
or impossible. Shift is a post-MVP enhancement; until then, the 400 response is the documented behavior.
Note also that the slot's positions must stay below `n_ctx_slot` on every decode step: the overflow
check alone is not enough, because a long generation that never hits `max_tokens` will fill the slot
(KV store writes at `positions`; out-of-range positions would corrupt memory). Track `current_pos` and
stop with `finish_reason: "length"` when it reaches `n_ctx_slot`.

---

## Implementation Plan

### Phase 0: Architecture Prerequisites (no HTTP yet)

**Status: implemented (rev 3).** All three items are done with tests.

These refactors are required before any slot can exist; each is independently testable via `cargo test`.

1. **Per-slot `GraphCache`**: `Qwen2Graph::forward_cached` takes a `&mut GraphCache`, and
   `ModelDef::forward_graph_cached` is the server path; the process-global `graph_cache()` static and
   the `forward()` wrapper were removed in [#799](https://github.com/yusiwen/minfer/issues/799).
2. **Configurable `n_ctx`**: `forward_cached` sizes KV regions from its `n_ctx` argument and asserts
   `positions < n_ctx` before execution (panic instead of KV-region overflow).
3. **Byte-level tokenizer API**: `Tokenizer::decode_bytes(&[u32]) -> Vec<u8>` +
   `complete_utf8_prefix_len` in `src/tokenizer.rs` (no `from_utf8_lossy`).

Test: `forward_cached_isolates_kv_between_caches` — two caches interleaved stay bit-identical,
smaller `n_ctx` gives identical prefill logits, out-of-range positions are rejected.

### Phase 1: Sampler Extensions (`src/sampler.rs` + generation loop)

**Status: implemented (rev 4).** All items are done with unit tests; CLI smoke-tested against the
cached Qwen2.5-0.5B model (stop truncation, penalties, Chinese output without U+FFFD).

1. Merge frequency/presence into the penalty pass: extend `apply_repetition_penalty` →
   `apply_penalties(logits, prev_tokens, repeat, freq, presence)` per the formula in
   [Sampling Parameters](#sampling-parameters); keep behavior identical when freq/presence are 0.
2. `prev_tokens` seeding: extract the CLI's prompt-tail seeding (`crates/minfer-cli/src/main.rs`) into a helper the
   server's slot prefill also calls.
3. Stop-string matcher: implement byte-wise suffix matching over `pending_bytes`; unit-test with
   multi-byte stop strings split across tokens.
4. Keep the existing sampler chain order (penalties → top-k → top-p → temperature).

### Phase 2: Core Infrastructure

**Status: implemented (rev 5).**

**Files (created in rev 5):**
- `crates/minfer-cli/src/server/mod.rs` - Server module root (router, handlers, worker spawn)
- `crates/minfer-cli/src/server/types.rs` - Request/response types, validation, ApiError
- `crates/minfer-cli/src/server/chat.rs` - Generation loop + StreamEvent + worker_loop
- `crates/minfer-cli/src/server/slot.rs` - Slot / SlotPool (per-slot GraphCache + n_ctx_slot)

**Dependencies to add:**
- `axum` - HTTP framework
- `tokio` - Async runtime
- `tower-http` - CORS middleware
- `uuid` - Request ID generation
- (`tokio-stream`, `futures-util` - SSE stream adapters; `ModelDef: Send + Sync` added for the worker)

### Phase 3: Chat Endpoint

**Status: implemented (rev 5).** `ChatCompletionRequest::parse` + `resolve` (llama.cpp defaults),
`render_messages` multi-message template + ChatML fallback, non-streaming chat completions on a
single slot via the worker thread + channel; curl-verified (JSON shape, usage, validation 400s).

### Phase 4: Streaming

**Status: implemented (rev 5).** SSE role chunk → content chunks → finish chunk → `[DONE]`;
UTF-8-safe incremental decoding (`decode_bytes` + `complete_utf8_prefix_len` holdback); stop-string
truncation runs on the **full** generated byte stream before emission (see Revision 5 note about the
split-across-tokens stop fix); curl-verified.

### Phase 5: Multi-Slot

**Status: implemented (rev 5).** `Slot` owns a `GraphCache` + `n_ctx_slot`; the serial worker drains
the job queue one slot at a time (busy slots defer — no 503 there); concurrent requests
curl-verified (serialized). *(Rev 5 history: the queue was unbounded on both paths then. Since
[#150](https://github.com/yusiwen/minfer/issues/150)/[ADR-0059](./adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md)
the batched path bounds it at `MINFER_QUEUE_MAX` and refuses at the bound and during a drain; the
serial path still waits in the channel.)*

### Phase 6: Polish

**Status: implemented (rev 5).** `GET /v1/models`, `GET /health`, `ApiError` with numeric `code`
(llama.cpp `format_error_response` shape), CLI flag `--server [--port] [--n-ctx] [--n-slots]`
(defaults: port 8080, n_ctx 4096, n_slots 1).

---

## Testing Strategy

### Unit Tests

- Request parsing (valid and invalid inputs; missing `messages`, unknown `role`, array `content` → 400)
- Response formatting
- Chat template rendering with multiple messages (incl. ChatML fallback preserving all roles)
- Slot allocation and release
- **Sampler:** frequency/presence penalty formula (incl. zero-frequency identity with the old repeat
  penalty); penalty window seeding from the prompt tail
- **Stop strings:** suffix matching, multi-byte stop strings split across token boundaries, truncation
  content correctness
- **UTF-8:** `decode_bytes` round-trip; incomplete-sequence holdback across tokens (no `U+FFFD` in
  streamed output)

### Integration Tests

- Non-streaming chat completions
- Streaming chat completions
- Concurrent requests (queueing behavior: the batched path queues up to `MINFER_QUEUE_MAX` and answers `503` past the bound and during a drain; the serial path waits in the job channel)
- Context overflow handling (400 + `exceed_context_size_error`; `finish_reason: "length"` at
  `n_ctx_slot` without overflow)
- Stop-string termination in both modes

### Compatibility Tests

- Test with OpenAI Python client
- Test with curl
- Test with existing chat UI tools
- Compare sampler behavior vs the minfer CLI for identical params (temp/top_k/top_p/repeat) and vs
  llama.cpp server for identical prompts + penalties

### Performance Tests

- Measure tokens/second for single slot
- Measure latency under concurrent load
- Compare with llama.cpp server
