# Usage

Examples use the built binary (`cargo build --release` first — see the
[Build section](https://github.com/yusiwen/minfer/blob/master/README.md#build) of the project README); `cargo run --release
-- …` works identically.

```bash
./target/release/minfer <model> [prompt] [OPTIONS]
```

`<model>` can be a local path, a download URI, or a cached model name:

| Format | Example |
|--------|---------|
| Local file | `~/models/qwen2.gguf`, `./model.gguf`, `/abs/model.gguf` |
| Hugging Face | `hf:Qwen/Qwen2-0.5B-GGUF:qwen2-0.5b-q4_0.gguf` (auto-download) |
| Ollama | `ollama:qwen2.5:0.5b` (pull) |
| Cached model name | `qwen2.5-0.5b-instruct-q4_0` (resolved from `~/.cache/minfer/models`, see `list`) |

If `prompt` is omitted, minfer reads from stdin. Run `minfer --help` for the full
option list. The subcommands are:

| Command | Purpose |
|---------|---------|
| `<model> [prompt] [OPTIONS]` | single-shot generation |
| `serve [--port N] [--n-ctx N] [--n-slots N] <model>` | OpenAI-compatible HTTP server |
| `info <model>` | print GGUF metadata + key tensors |
| `download hf <repo> [quant]` / `download ollama <model>[:tag]` | fetch models |
| `list` | list locally cached models |
| `viz [--port N] <model>` | self-contained viz server (default port 8081) |
| `bench [-p N] [-n N] [-r N] [-o md\|csv\|json] <model>` | perf test: `pp<P>` prefill / `tg<T>` decode, mean ± stddev over reps |
| `specverify [-p N] [-r N] [-o json\|md] <model>` | D5-1a gate bench: batched verify cost C_T(nt) + per-token amortization at deep KV |

Sampling and runtime options:

- `--temp <T>` — sampling temperature (default 0.8; `--greedy` = greedy decoding)
- `--top-k <K>` / `--top-p <P>` — top-K / nucleus sampling (defaults 40 / 0.95)
- `--repeat-penalty <N>` — repeat penalty (default 1.1; 1.0 = off), plus
  `--frequency-penalty` / `--presence-penalty`
- **F3 sampler set** ([#48](https://github.com/yusiwen/minfer/issues/48)) — every default below
  leaves the pre-F3 chain unchanged:
  - `--min-p <P>` — drop tokens whose probability is below `P * max` (0 = off; 1.0 = argmax only)
  - `--typical <P>` — locally typical sampling (1.0 = off; 0 keeps the single most typical token)
  - `--xtc-probability <P>` / `--xtc-threshold <T>` — XTC: with probability `P`, exclude the top
    choices whose probability is at least `T` (`T` <= 0.5; 0 = off)
  - `--dry-multiplier <N>` — DRY (Don't Repeat Yourself) penalty strength (0 = off), with
    `--dry-base <N>` (default 1.75), `--dry-allowed-length <N>` (default 2),
    `--dry-penalty-last-n <N>` (default 64) and two breaker spellings, never guessed from each
    other's characters ([#118](https://github.com/yusiwen/minfer/issues/118)):
    - `--dry-sequence-breakers <L>` — restart sequences as *token ids*, e.g.
      `--dry-sequence-breakers 198;13,2` (`;` between sequences, `,` between ids)
    - `--dry-sequence-breaker <S>` — restart sequences as *strings*, llama.cpp's spelling:
      singular, repeatable, one breaker per flag, `none` clearing the list, e.g.
      `--dry-sequence-breaker ':' --dry-sequence-breaker '\n'`. Each string is resolved against the
      loaded vocabulary — every token sequence that overlaps it — before generation starts. A
      breaker that matches no token, one longer than 40 characters, or one whose tail needs more
      than 20 tokens is a **startup refusal** that names the value; llama.cpp truncates or skips
      these instead.
    - Neither spelling has a default: with `--dry-multiplier > 0` and no breaker flag, minfer uses
      no breakers at all. This is a deliberate divergence from llama.cpp, whose CLI carries four
      built-in breakers (`\n`, `:`, `"`, `*`) and clears them on the first `--dry-sequence-breaker`.
      Adopting them would change the token stream of every existing DRY-enabled run, so that is
      left to a separate decision rather than folded into the string-form port.
  - `--mirostat <0|1|2>` — mirostat off / v1 / v2, with `--mirostat-tau <N>` (target surprise in
    bits, default 5.0), `--mirostat-eta <N>` (learning rate, default 0.1) and `--mirostat-m <N>`
    (v1 estimator window, default 100). In mirostat mode the temperature is ignored (mirostat's
    `mu` truncation subsumes it); `--temp 0` still means greedy. Mirostat cannot be combined with
    `--spec-draft`.
  - `--logit-bias <L>` — add to raw logits: `ID:BIAS` pairs separated by `,`, repeatable, e.g.
    `--logit-bias 15043:-2.0,198:1.5`. A token id outside the vocabulary, or a bias outside
    `[-100, 100]`, is refused at startup.
  A nonsensical value for any of these is refused at startup (exit 1), never silently ignored.
- **F2 constrained decoding** ([#47](https://github.com/yusiwen/minfer/issues/47)) — mutually
  exclusive; an unsupported construct is refused at startup (exit 1) with the offending token:
  - `--grammar <FILE>` / `--grammar-str <GBNF>` — constrain sampling to a GBNF grammar
  - `--json-schema <FILE>` / `--json-schema-str <JSON>` — constrain sampling to a JSON Schema
    (compiled to GBNF internally)
  The grammar is compiled once against the loaded vocabulary; the mask is applied inside the
  sampler, after the penalties/DRY and before the greedy shortcut, so `--greedy` respects it.
  `--spec-draft` cannot be combined with a grammar (a verify round samples several rows from one
  automaton state). The accepted GBNF and JSON-Schema subsets, and every construct that is
  refused, are catalogued in [GRAMMAR-DESIGN.md](./GRAMMAR-DESIGN.md). One narrowing is worth
  knowing: object properties are accepted in the order the compiler sees the keys —
  `serde_json`'s map order, alphabetical unless `preserve_order` is enabled — and `oneOf` is
  compiled as `anyOf`. Example:
  ```bash
  minfer model.gguf "Give me a person" --json-schema-str \
    '{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,
      "maximum":150}},"required":["name","age"],"additionalProperties":false}'
  # -> {"age": 25, "name": "John Doe"}
  ```
- `--stop <STR>` — stop generation at this string (repeatable)
- `-n, --n-predict <N>` — max tokens to generate (default 512)
- `--seed <N>` — RNG seed for sampling
- Speculative decoding (D5-R, [ADR-0017](./adr/0017-speculative-decoding-refuses-what-it-cannot-carry.md)) —
  a draft model proposes, the target verifies the proposals in one batched forward:
  - `--spec-draft <model>` — the draft model (any supported GGUF)
  - `--spec-draft-n <N>` — drafted tokens per round (default 2, so the verify batch is `N + 1`
    rows)
  - `--spec-draft-adaptive` — pick `d` per round from the per-depth acceptance and cost EWMA,
    capped at 8 unless `--spec-draft-n` sets a smaller cap
  `--spec-draft-n` and `--spec-draft-adaptive` are no-ops without `--spec-draft`. Speculative
  decoding refuses mirostat and a grammar (both named above), because a verify round samples
  several rows from one shared RNG, or from one automaton state.
- `--n-ctx <N>` — sizes the KV cache (clamped to the model's max context)
- `-t, --threads <N>` — CPU worker threads
- `--gpu <N>` — CUDA device index; unset auto-selects the highest compute capability. Ignored on
  CPU and Metal, where there is nothing to index.
- `--backend <name>` — F4: fence the run to a set of backends. Repeatable, and both the
  comma-separated (`--backend cpu,cuda`) and the `=`-joined (`--backend=cpu`) forms work; the
  names `cpu`, `metal` and `cuda` are matched case-insensitively. `cpu` stays allowed whatever
  is named — it is the fallback — so `--backend cpu` is how a run is forced onto the CPU. Unset =
  every backend this build has; `MINFER_BACKENDS` is the environment form of the same surface,
  and the flag wins when both are set. It is extracted before subcommand dispatch, so `serve`,
  `viz`, `bench` and `specverify` honour it too. Three distinct refusals, each naming what it
  rejected: an unknown name (`unknown backend 'nope'; known backends are: cpu, metal, cuda`), a
  name this build does not contain (`backend 'cuda' is known but not compiled into this build:
  the CUDA backend is compiled only with --features cuda`), and a name this machine cannot use
  (`backend 'cuda' is compiled in but not available on this machine: <why>`).
- `--gpu-layers <N|auto>` — E5: run the first `N` transformer blocks on the device and the rest
  on the CPU (`0` = CPU only; unset/`MINFER_GPU_LAYERS` = every block the device can hold, the
  pre-E5 behaviour; `auto` = as many as the budget allows). The placement is printed at load
  (`offload: 4 of 24 blocks on cuda, 20 on cpu; embed/output on cpu (32.0 MiB of device
  weights; --gpu-layers 4)`), and the tensors outside the blocks — `token_embd`, the final norm
  and `lm_head` — stay on the CPU unless every block is offloaded.
- `MINFER_GPU_MEM <MiB>` — the weight budget `auto` fits into; unset = three quarters of the
  device's free bytes (the same default the activation gate uses). `auto` also holds back a
  quarter of that budget for the KV arenas and the activation pool, and reports what it decided
  (`offload: … auto: 5 of 24 blocks fit — weights budget 64 MiB, 16 MiB reserved for
  KV/activations; MINFER_GPU_MEM=64 MiB`). Without a device that reports free memory (Metal
  today) `auto` needs `MINFER_GPU_MEM`.

Three flags describe the run instead of changing how it decodes:

- `--meta` — dump the GGUF's metadata KV pairs and the key tensors (`token_embd`, the norms,
  `lm_head`) — the same two dumps `minfer info <model>` prints. Unlike `info` it does **not**
  stop there: the model still loads and generation proceeds, so it is the flag form for "show
  me the file, then answer".
- `--dump-graph <PATH>` — export the compute graph the run just built (build → assign → fusion,
  with the real backend assignment and the same fusion environment toggles as the live path) as
  Graphviz DOT. It runs **one prefill**, writes the file, prints `Graph DOT exported to <PATH>
  (<n> nodes)` and exits before decoding.
- `--dump-graph-json <PATH>` — the same graph as the JSON the `viz/` web visualizer reads. It
  prints `Graph JSON exported to <PATH> (<n> nodes, <kind>)`, where `<kind>` names the phase the
  graph was built for, and also exits before decoding.

`Ctrl-C` during a run cancels it at the next token boundary. What was generated is already on
stdout, the run prints `[cancelled] SIGINT — N of M requested tokens` and exits **130**. The check
is between tokens, never inside a forward pass, so a signal that arrives during one is honoured at
the next token. An embedding host gets the same seam as `GenerateParams.cancel` (a
`minfer::engine::CancelToken`), and `GenerateOutcome.cancelled` says the run stopped that way
([#796](https://github.com/yusiwen/minfer/issues/796)).

`--cnv` takes the same seam with one difference, because a REPL outlives a turn. The **first**
Ctrl-C cancels the running turn: the partial answer stays, the reply is recorded, and the next turn
continues from it (it writes the pending end-of-turn marker first). The prompt comes back. A
**second** Ctrl-C — or one at the `> ` prompt, where no turn is running — exits **130**
([#800](https://github.com/yusiwen/minfer/issues/800)). An embedding host drives a turn the same
way: `TurnParams.cancel` carries the token and `TurnOutcome.cancelled` reports it.

## Chat templates and tokenizer

Chat rendering uses the model's own `tokenizer.chat_template` from the GGUF. The
published Qwen2.5/Qwen3 templates use Python string methods
(`content.split('</think>')`, `.lstrip('\n')`) that minijinja does not provide
natively; minfer supplies them through minijinja's unknown-method hook with
CPython semantics, so those templates render as published. That is what makes
Qwen3's think-block handling and tool-call formatting reach the model.
Reference renderings — multi-turn, a system message, a generation prompt, a
`<think>`-reasoning turn — are committed under `tests/fixtures/chat/` with their
provenance.

A template the engine cannot compile or render is an **error**, never a generic
prompt:

```
Error: chat template error — unsupported template construct: unsupported Python str
method `format` (template line 41); minfer refuses to fall back to a generic
ChatML prompt. Supported Python str methods: capitalize, count, endswith, find,
join, lower, ljust, lstrip, replace, rfind, rjust, rsplit, rstrip, split,
splitlines, startswith, strip, title, upper.
```

`encode` and `format` are the two deliberate exceptions to that list: `encode`
returns bytes, which is not a template value, and `format` needs CPython's
format-spec mini-language. Both are refused **by name** like any other
unimplemented construct (see §2.2 of the design record), never silently ignored.

The CLI exits before inference, `serve`/`viz` refuse to start (checked before the
worker thread is spawned), and a per-request refusal is an HTTP `400`. The generic
ChatML renderer survives only for a GGUF that has no `tokenizer.chat_template` at
all. The startup path prints a one-line notice when that happens, and **every**
path renders that ChatML — including the single-turn CLI.

### Overriding the template, and time-dependent templates

`--chat-template <FILE>` (on the CLI and on `serve`/`viz`) reads a template file
and uses it instead of the GGUF's own copy. The file is read and validated
**before the model loads** — it needs no GGUF. A broken template therefore costs a
file read and a non-zero exit (the CLI, `serve` and `viz` alike), with the file named:

```
Error: chat template error — template file: /tmp/model.jinja: unsupported Python str
method `format`; minfer refuses to fall back to a generic ChatML prompt. …
```

`--chat-template` and `--no-template` are mutually exclusive (one names the
template, the other says use none), so giving both is an error naming both flags.
`--no-template` on its own still bypasses template rendering entirely.

A request's `tools` reach the template as the client wrote them (§Tool calling), and the
template's `| tojson` emits CPython's `json.dumps` bytes — `", "`/`": "` separators, no HTML
escaping, `indent` honoured, any other keyword refused by name. A tools-free render is unchanged
(transformers' `tools=None`).

`strftime_now(fmt)` is available to templates, with a fixed directive subset:
`%Y %y %m %d %H %M %S %F %T %b %%`. Any other directive is refused by name rather
than printed literally. A template that prints the current time is
non-deterministic by nature. The conversation path detects when the turn's
rendering does not extend the previous one, and re-renders the whole history
instead of appending a delta (see `docs/CLI-CONVERSATION-PLAN.md` §5.4).

The tokenizer is byte-level BPE and is equally strict about what it does not
implement. `tokenizer.ggml.model` selects the engine:

- `gpt2` — byte-level BPE.
- `llama` — SentencePiece: score-driven merges over a `▁`-escaped text, `<0xXX>` byte
  fallback, no `pre` rule, no normalizer.
- `bert` — WordPiece: greedy longest match over `▁`-prefixed words with a per-word
  `<unk>`, BERT's normalizer from `tokenizer.ggml.normalizer.*`, no `pre` rule.
- `t5` — unigram: the file's precompiled charsmap, the whitespace flags, then a
  score-weighted Viterbi, one `<unk>` per unmatched run.
- `gemma4` — BPE over raw UTF-8: spaces escaped to `▁`, a newline-run rule derived
  from the model value, an all-newline-piece shortcut and `<0xXX>` byte fallback.
- `rwkv` — a greedy longest match over the vocabulary's decoded bytes, one `<unk>`
  per unmatched byte.
- `plamo2` — a backward DP over the file's own scores with `<0xXX>` byte fallback.
- `hybriddna` — the `gpt2` engine plus the `<dna>` k-mer block.
- `none`/`no_vocab` — a vocabulary-less file: `minfer info` works, text↔id is a
  named refusal.

Every other value, and a **missing** key, **refuse the load** naming it
(ADR-0045–ADR-0052).

For the BPE engine, `tokenizer.ggml.pre` selects the pre-tokenization rule:
`qwen2` (alias `deepseek-r1-qwen`), `qwen35`, `llama-bpe` (aliases `llama3`,
`llama-v3`) or `lfm2` (the last two share the Llama 3.x pattern, whose only
difference from `qwen2` is `\p{N}{1,3}`). An unknown or missing value, an empty
merge table, or a vocabulary missing any of the 256 byte tokens **refuses the
load** with the offending value named; SentencePiece likewise refuses an empty
score array or a missing `<0xXX>` byte token. Token ids match the reference
(transformers `AutoTokenizer`, or llama.cpp `llama-tokenize` on the same GGUF)
byte for byte over the corpus committed in `tests/fixtures/tokenizer/`.

Special tokens are matched as single ids before BPE, from the file's own
declarations: `tokenizer.ggml.token_type` 2 (UNKNOWN) / 3 (CONTROL) / 4
(USER_DEFINED), plus every id a `tokenizer.ggml.*_token_id` role names. Nothing
is inferred from a token's name, and no token the vocabulary lacks is ever
matched (ADR-0043).

The tokenizer applies the **NFC** normalizer when the rule's reference `tokenizer.json`
declares one. `qwen2`/`qwen35` do, so a decomposed input (`e` + a combining accent)
tokenizes exactly like its composed form; `llama-bpe` declares none, so its input is left
exactly as it arrived ([#132](https://github.com/yusiwen/minfer/issues/132) S1/S3,
[#564](https://github.com/yusiwen/minfer/issues/564), ADR-0044). llama.cpp applies no
normalizer for byte-level BPE, so on non-NFC input the Qwen families differ from it by
design; minfer follows the model's own `tokenizer.json`. DRY sequence breakers are matched
byte-for-byte against the vocabulary (only their tokenized tails are normalized, and only
where the rule declares it).

## Multi-turn conversation

`--cnv` (docs/CLI-CONVERSATION-PLAN.md): append-only KV + incremental template
rendering — each turn only prefills the new message delta, the whole
conversation accumulates in the KV cache:

```bash
./target/release/minfer --cnv qwen2.5-0.5b-instruct-q4_0           # interactive REPL
./target/release/minfer --cnv -st qwen2.5-0.5b-instruct-q4_0 "hi"  # single turn
```

In-conversation commands: `/exit` `/quit`, `/clear`, `/regen` (regenerate the
last reply), `/help`; EOF (Ctrl+D) exits.

Conversation options:

- `-st, --single-turn` — run one turn, then exit
- `--system <STR>` — system prompt
- `-mli, --multiline-input` — submit input on an empty line
- `--color on|off|auto` — color output (default auto = tty)
- `--session <FILE>` (with `--cnv`) — save/load the conversation. `FILE` is the
  history as JSON; `FILE.kv` is a **KV session companion** written next to it (C5)
  that carries the rows those messages were rendered into, plus the host state they
  belong to. On start a matching companion is resumed and the history is **not**
  re-prefilled — the run prints `resumed N message(s) and M KV row(s) … — 0 tokens
  prefilled`; anything that does not match this run (another `--n-ctx`, another
  model's `n_kv_embd`, another `MINFER_CACHE_TYPE`, a history the user edited, an
  older file version) prints the reason and falls back to re-rendering the JSON,
  which is always correct if slower. On overflow the oldest turns are dropped
  automatically and generation continues: the dropped turn's KV rows are removed in
  place and the tail is re-based (Phase C / C2), so only the new turn's delta is
  prefilled. `MINFER_NO_CONTEXT_SHIFT=1` forces the older, exact "drop the turns and
  re-prefill the rest" behaviour; an engine that cannot move rows — e.g. Metal,
  where it is Phase G — falls back to that path on its own and says so on stderr.

Qwen3-style `<think>…</think>` reasoning blocks are gray-highlighted
(single-shot mode too, when stdout is a terminal or `MINFER_COLOR=1`).

## OpenAI-compatible HTTP server

Continuous batching (the worker composes one decode batch across the active slots
instead of one forward per slot — Phase E / E2) is **on by default when the
model's forwards run on CUDA or Metal, and off on CPU** (E6; Metal joined in
[#44](https://github.com/yusiwen/minfer/issues/44) part (b), 2026-10-06). The default was
decided by measurement, not assumption: on this project's reference CPU batching measured
*slower* than serving requests one at a time (0.49x on 7B Q4_K_M, 0.88x on 0.5B Q4_0,
`--n-slots 4`), while on the GB10 it measured **1.97x faster** (7B Q4_K_M, four identical
prompts, equal work, `--n-slots 4`, default settings).

**Both readings are dated, and both are historical.** The CPU pair is the E2 record's step 3
(**2026-09-17**); the GPU 1.97x is E6's re-fetch with the default and no environment variable
(**2026-09-19**, matching E2's 1.9x of 2026-09-18 within noise). All three predate the
cross-request prefix **sharing** described below (C8a/C8b, 2026-09-21/22). The CPU figure
therefore prices a per-request prefill that sharing has since made avoidable, and the reason the E2
record gave for it — concurrency forfeits the cross-request prefix reuse each slot otherwise
keeps — no longer holds. They are history, not a current claim; the boxes, the workloads and
the tables are in the E2 and E6 records of
[`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md) §5.

**`--n-slots` does not cap a request.** The arena is divided among the slots as an *initial,
elastic* share only: the server starts from `n_ctx / n_slots` per slot, but a request's real
bound is the whole `n_ctx`. When a request needs more than its share, admission reclaims
cells from idle slots (releasing their cached prefixes) and the allocator moves whatever runs
are in the way, so a busy neighbour cannot block it (C7/C7b, the same plan §5). Admission skips
a slot that is **lending** its prefix to another request: its rows are the sharer's data, and
its run stays reserved until the share ends (ADR-0083). While a slot lends, it takes only a
prompt that reuses at least the lent rows — anything else is placed on another slot, or
answered `503` with the lending slot named. The serial
path (`MINFER_BATCH=0`) is the exception: its per-slot graph region really is `n_ctx /
n_slots` cells.

- `--slots-file <PATH>` (batched engine only) — resume the server's slot contexts from
  `PATH` at startup and rewrite it after every completed request (C5 S2). A request whose
  prompt matches a restored slot's tokens prefills only its own delta; the file also carries
  the KV rows, so a restart no longer re-prefills the conversations that had finished. The
  startup line prints the size it will write per request (about 12 MiB for a 0.5B/512-row
  arena), because that cost is a decision. A snapshot from another `--n-slots` or `--n-ctx`
  (or another model / KV element type) is refused loudly and the server starts empty.
- `MINFER_BATCH=1` forces batching on (this is how to batch on CPU, for
  experiments or for a machine where your own measurement says it wins).
- `MINFER_BATCH=0` forces it off.
- Any other value warns and uses the device default.
- `MINFER_QUEUE_MAX` bounds how many accepted requests may **wait** for a slot on the
  batched path (default 64, the job channel's capacity, clamped to at least 1). It is a
  policy knob — how long a client may wait — so it is documented with the policy in
  §"Slot saturation" rather than here.
- `MINFER_N_BATCH` sizes the **prefill chunk** (E3): default 2048 tokens, a no-op for a
  prompt that fits, remainder-last so the final forward carries the tail row, and the
  other slots take a decode step *between* chunks. `MINFER_N_BATCH=0` disables chunking
  (one forward per prefill, the pre-E3 behaviour) and a non-numeric value falls back to
  the default; the startup line prints what was resolved:
  `[server] prefill chunks: 2048 tokens (default; MINFER_N_BATCH=0 disables chunking)`.
- Metal joined the default only once it could take the node the batched path needs: until
  [#44](https://github.com/yusiwen/minfer/issues/44) part (b) (2026-10-06) `supports_attn_span()`
  was false there, so batching would have failed loudly instead of serving and Metal stayed
  opt-in. The explicit switch is no longer needed.
- The server prints its choice at startup:
  `[server] batching: on (device cuda; MINFER_BATCH=1 forces it on, =0 forces it off)`.

Two fuse-related switches are easy to confuse (D3):

- `MINFER_NO_FUSE_QKV=1` / `MINFER_NO_FUSE_FFN=1` **disable** the corresponding
  decode fusion (the decoder builds the plain matmul/rope/store — or gate+up+
  silu+mul — path instead).
- `MINFER_FFN_COMPOSITION=1` keeps the FFN fusion but builds it as the proven
  **composition** (concat matmul + gate/up windows + in-place SwiGLU) instead of the
  hand-written fused node. It is the reference the A/B is run against, and it is
  ignored with a warning on a backend without offset views (Metal until G5).

The KV cache type is its own switch (C4): `MINFER_CACHE_TYPE=f32|f16|q8_0`, strict. An unknown
value fails the load on every device. `f16` resolves to `f32` on the CPU (no f16 KV kernel
there), and `q8_0` is refused where the attention kernel has no packed read; it is
supported on the **CPU, CUDA and Metal** (Metal since
[#310](https://github.com/yusiwen/minfer/issues/310)). The auto policy never selects
`q8_0` — it stays an explicit opt-in ([#849](https://github.com/yusiwen/minfer/issues/849),
[record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md)). A packed `q8_0` cache is 3.76×
smaller and, since C4 S2, is read by a fused `Q8_0 × Q8_0` K dot with V accumulated out of
the cell; `MINFER_NO_FUSED_Q8_KV=1` restores the older dequantize-into-a-scratch read for
the A/B. Details, numbers and the named tolerance class: `docs/BACKENDS.md`,
`docs/ARCHITECTURE-EXECUTION-PLAN.md` §5 (C4).

Two environment switches around the GPU are easy to get wrong:

- `MINFER_DISABLE_CUDA` is checked for **presence**, not value: setting it to
  `0` *disables* CUDA (and therefore also turns the batching default off, since
  the model then runs on CPU). To force the CPU path deliberately use
  `MINFER_DISABLE_CUDA=1`; to use the GPU, leave it unset.
- On CUDA, batched *prefills* stay per request by construction (`fa_prefill` tiles one query
  tile against one KV window — E1b), so `--n-slots` concurrency still pays one prefill per
  request there. The batched-decode win is unaffected.
- Prefix reuse across slots is a **share, not a copy**, wherever the attention kernel gathers a
  `kv_map` (CPU, CUDA, and Metal since [#362](https://github.com/yusiwen/minfer/issues/362)):
  admission points the arriving request at the donor slot's rows and no byte is copied. A
  device that cannot gather, and any device at all under `MINFER_NO_KV_SHARE=1` (the A/B
  switch), falls back to C8a's row copy — either way the arriving request prefills only its own
  suffix. A share is a **loan**: the donor's run is pinned (it cannot be released, and the donor
  slot will not take a prompt that does not reuse the lent rows) until the last sharer finishes
  (ADR-0083). Concurrency therefore trades a little slot elasticity for one copy of the prefix bytes.

### Slot saturation

A request that arrives while **every** engine slot is busy **waits** for one, up to a
bounded queue depth: `MINFER_QUEUE_MAX`, default 64 (the job channel's own capacity).
The worker admits one job per idle slot, oldest first, so a queued request is served as
soon as a slot frees and a younger arrival cannot overtake it. While it waits,
`minfer_queue_depth` (`requests_total - jobs_admitted_total`) is the real backlog and
`minfer_worker_pending_jobs` is the worker's own share of it (the decision is
[ADR-0059](adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md)).

A third case answers an error: if the inference worker has **stopped**, every
later request is refused `503 unavailable_error` with a message that names the
state (`the inference worker is down: …`) rather than the old "shutting down" from
a send error. A worker that ended with its resources intact (the counted
no-progress bound) is **restarted** with a bounded backoff — 100 ms doubling to
2 s, at most five attempts — so the refusal covers that window and the case where
the cap was reached. A panic unwinds past the return and **disables** instead
(there is nothing to restart from). `/metrics` exposes `minfer_worker_stops_total`
and `minfer_worker_restarts_total`, and the log carries one `worker.stopped`,
`worker.restarted` or `worker.disabled` event per transition
([#731](https://github.com/yusiwen/minfer/issues/731)).

Only two saturation cases answer an error, both `503 unavailable_error`:

- the queue is full: the **newest** arrival is refused
  (`{"error":{"code":503,"message":"the queue is full","type":"unavailable_error"}}`),
  so the oldest waiters keep their place;
- the server is draining: a job accepted but not yet admitted is answered
  (`"server is draining"`) instead of being abandoned when `MINFER_DRAIN_MS` expires.

On the streaming transport the status line is already `200`, so the signal is a `data:`
**error frame** carrying the same error object (followed by `[DONE]`) — not an empty
stream a client could mistake for a generation that produced nothing.

`minfer_jobs_dropped_total` moves by exactly one per refused request, and
`minfer_requests_failed_total{class="unavailable_error"}` moves too: the request was
accepted, so its terminal error is a *failed* request. `minfer_requests_rejected_total`
is the different, earlier signal — a refusal **before** queueing (draining, or the
worker gone). The serial path (`MINFER_BATCH=0`) has no worker-side queue: its one
worker pulls a job at a time and the handler's `send().await` is the backpressure, so
requests wait in the channel. Same policy, different mechanism.

### Structured output (F2)

`/v1/chat/completions` accepts OpenAI's `response_format` and a llama.cpp-style `grammar`
extension:

| Field | Effect |
|---|---|
| `"response_format": {"type": "text"}` (or absent) | no constraint |
| `"response_format": {"type": "json_object"}` | any single JSON value |
| `"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {…}}}` | the compiled schema (`name` and `strict` are accepted and ignored) |
| `"grammar": "root ::= …"` | a GBNF grammar inline |

`grammar` together with a non-text `response_format` is a `400` (one grammar per request, never a
precedence rule), and so is any unsupported GBNF/schema construct — the schema is compiled on the
handler side, before the request takes a slot, so the error is an HTTP `400` with the offending
construct named, not a truncated generation:

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Give me a person"}],
  "temperature": 0, "max_tokens": 40,
  "response_format": {"type":"json_schema","json_schema":{"name":"person","schema":
    {"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,
     "maximum":150}},"required":["name","age"],"additionalProperties":false}}}}'
# {"choices":[{"message":{"content":"{\n  \"age\": 25,\n  \"name\": \"Qwen\"\n}"}}]}
```

A grammar is **per request**: the compiled automaton is shared by `Arc` and each request (serial
or batch slot) carries its own position, so slots cannot perturb each other. A response body never
ends mid-character: if a generation stops with a partial UTF-8 sequence pending, those bytes are
dropped (with a printed note) rather than decoded to `U+FFFD`.

### Tool calling (#597/#614/#699)

`/v1/chat/completions` accepts OpenAI's `tools` and `tool_choice` on the **prompt** side: the
definitions are rendered into the prompt by the model's own template, exactly as the client wrote
them.

| Field | Effect |
|---|---|
| `"tools": [{"type":"function","function":{"name":"get_weather","parameters":{…}}}]` | the array is passed through verbatim — the client's key order and any unknown key included, because the template echoes each entry with `| tojson` |
| `"tool_choice": "auto"` (or absent) | the definitions are rendered |
| `"tool_choice": "none"` | the prompt is rendered **without** them; a call the model writes anyway is still extracted (the parser does not depend on `tools`) |
| `"tool_choice": "required"` or `{"type":"function","function":{"name":…}}` | enforced with a grammar over the model's own call format and the selected tool's `parameters` schema: `<tool_call>` (Qwen2/Qwen3), `[TOOL_CALLS] [{…}]` (Mistral Nemo), `[TOOL_CALLS]name[ARGS]{…}` (Ministral 3), `<|python_tag|>{"name":…, "parameters":…}` (Llama 3.1), `<tool_call><function=…>` (Qwen3.5) or `<|tool_call>call:…` (Gemma 4). A template whose format the table does not recognise, or a schema the grammar compiler cannot express, is a named `400` |
| `"tools": []` | `400` — "no tools" is the absence of the field |

A malformed entry (not an object, `type` other than `"function"`, a missing or empty
`function.name`) is a `400` naming the index, and `tool_choice` without `tools` is a `400` too.
The prompt bytes are the reference's: `| tojson` emits CPython's `json.dumps` (`", "`/`": "`
separators, `ensure_ascii=False`, no HTML escaping) and object key order survives the parse.

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Weather in Paris?"}],
  "max_tokens": 64,
  "tools": [{"type":"function","function":{"name":"get_weather","description":"Weather.",
             "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "tool_choice": "auto"}'
```

A template that never puts the definitions into the prompt — a model whose template has no `tools`
branch, or a GGUF with no `tokenizer.chat_template` at all (the ChatML fallback has no tool format)
— is refused **by name** with a `400`, never answered `200` with a prompt that silently dropped
them.

A **request message is carried verbatim** (#613): an assistant turn's `tool_calls` renders through
the model template's own replay branch (the Qwen2.5 `<tool_call>` block, byte for byte against
transformers), the client's key order inside a message is preserved, and `name`/`tool_call_id`/any
vendor key passes through. A malformed entry — not the OpenAI shape
`{id, type: "function", function: {name, arguments}}` with `arguments` a JSON string — is a `400`
naming `messages[i].tool_calls[j]`, and `tool_calls: []` is refused like `tools: []`. A template
that would drop the call (no `tool_calls` branch, or the ChatML fallback) is refused **by name**
too, never answered `200` with the call silently missing.

**A completion's call is extracted** (#614): a call block the model writes comes back as
`choices[].message.tool_calls` with `finish_reason: "tool_calls"`, the arguments exactly as the
model wrote them (an object keeps its own bytes; a JSON string is decoded), and a synthesised
`call_…` id a client can echo as `tool_call_id`. Streaming sends a `delta.tool_calls` start chunk
followed by one arguments fragment; concatenating the deltas reproduces the non-streaming call.
Text outside a block stays `content`. A completion cut off inside a block is a `400` naming the
block, never a `200` with half a call in `content`.

The block's syntax comes from the model's own template (one row of the format table, ADR-0066).
Six formats are recognised:

- **Qwen2/Qwen3 (and Hermes):** `<tool_call>{"name": …, "arguments": …}</tool_call>`.
- **Mistral Nemo / Magistral:** one `[TOOL_CALLS] [{"name": …, "arguments": …}, …]` array; the
  array may hold one call or several.
- **Ministral 3:** `[TOOL_CALLS]get_weather[ARGS]{"city": …}`; the name is the text before
  `[ARGS]`, the JSON value after it is the arguments, one call per block and repeated blocks are
  separate calls.
- **Llama 3.1:** `<|python_tag|>{"name": …, "parameters": …}` per call, an optional `;` between
  calls; a completion that omits the tag is content, not a call.
- **Qwen3.5:** `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`;
  the values are text, the arguments are serialized to JSON, and `tool_choice` has an XML grammar
  over the tool's flat scalar schema (string/number/integer/boolean and enum/const); a nested or
  union schema is a named `400` (#715).
- **Gemma 4:** `<|tool_call>call:NAME{city:<|"|>Paris<|"|>}<tool_call|>`; the body is lenient
  JSON (unquoted keys, `<|"|>` strings), the arguments are serialized to JSON, and `tool_choice`
  has a dialect grammar over the schema (objects, arrays and scalars; unsupported constructs are a
  named `400`, #718).

A template whose call format the table does not recognise is a named `400` for `tool_choice`; all
six format rows can be constrained.

`tool_choice: "required"` and a forced function are **enforced** with a grammar over the same
row and the selected tool's `parameters` JSON Schema: the name is enumerated or fixed, and the
arguments are limited to the schema's shape (a closed schema refuses extra keys), so the returned
call is the one demanded. Qwen3.5's XML grammar uses the schema's keys and flat scalar text rules;
the extracted values are strings (ADR-0067/ADR-0071). Gemma 4's dialect grammar emits the schema's
objects, arrays and scalars in the lenient syntax (ADR-0073). A template the table does not
recognise, a schema the grammar compiler cannot express, a combination with `grammar`/a non-text
`response_format`, the speculative draft engine, or a forced name that is not in `tools` are each
a named `400`.

### Metrics and observability (F8)

`GET /metrics` returns a [Prometheus text](https://prometheus.io/docs/instrumenting/exposition_formats/)
snapshot (content type `text/plain; version=0.0.4; charset=utf-8`). It is served
from its own router state, so a scrape needs neither the tokenizer nor the job
channel and keeps answering while the model is busy. Rendering only reads atomics,
so scraping cannot perturb generation.

Family names and units (every family is `minfer_`-prefixed; `*_bytes` is bytes,
the per-op family is **seconds**, everything else is a count):

- Request lifecycle: `minfer_requests_total`,
  `minfer_requests_completed_total`, `minfer_requests_rejected_total` (refused
  before queueing: the server is draining, or the worker is gone),
  `minfer_requests_in_flight` (accepted and not yet finished — the drain
  surface), `minfer_jobs_dropped_total` (the worker could not place the job —
  including the queue bound of
  [ADR-0059](adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md)),
  `minfer_requests_failed_total{class="…"}` (an **accepted** request answered with
  a terminal error; one series per `ApiError` class, counted where the error
  becomes a response —
  [#157](https://github.com/yusiwen/minfer/issues/157)),
  `minfer_worker_stalled_total` (the worker's counted no-progress bound tripped:
  every live and queued request was answered `500 the worker stalled` and the
  worker stopped —
  [#196](https://github.com/yusiwen/minfer/issues/196)).
- Depth: `minfer_queue_depth` (`accepted - admitted`: the channel backlog plus
  the worker's pending deque — the one number neither thread can see alone),
  `minfer_worker_pending_jobs`, `minfer_requests_running` (occupying an engine
  slot now).
- Throughput: `minfer_prompt_tokens_total`, `minfer_completion_tokens_total`, and
  `minfer_completion_tokens_per_second` — generated tokens/s over a **trailing
  16-second window** (a lifetime average would keep reporting a startup burst on an
  idle server). Tokens are counted where the response is produced, so the batched
  and serial paths agree; a client that disconnects before its answer is complete
  is not counted, because those tokens were never delivered.
- Drain: `minfer_draining` (0/1), `minfer_drain_abandoned_requests` (still in
  flight when the deadline expired; 0 is a clean drain).
- Allocator (E4 `MemoryReport`, for the backend the server runs on):
  `minfer_memory_{weights,pool,live,peak_live,budget,headroom}_bytes`,
  `minfer_memory_idle_slots`, `minfer_memory_reserved_classes`. On an unbounded
  backend (CPU/Metal with no budget) the `budget`/`headroom` families are
  **omitted**, not reported as 0.
- KV arena: `minfer_kv_{layers,rows,region_bytes}`, `minfer_kv_packed` (1 for a
  packed Q8_0 cache), `minfer_kv_{reserved,owned,shared,free}_cells` (`free` counts the cells
  no live span covers: a released donor's shared rows stay taken, #829),
  `minfer_kv_{free_runs,sequences}`, and the C3/C8b counters
  `minfer_kv_{defrags,cells_moved,cows,cow_cells}_total`.
- Per-op timing (present **only** when the flag below is set):
  `minfer_op_seconds_total{op="matmul"}` and `minfer_op_calls_total{op=…}`. The
  interval is the scheduler's per-node dispatch, so it includes the backend's own
  prologue and excludes split-level syncs and cross-backend copies; only ops that
  actually ran appear.

Occupancy is a **live** reading: the worker republishes the allocator's numbers
after every step. On the batched path that is the one shared arena; the serial
path has one arena per slot, so it reports the arena of the slot that served the
last request.

Flags:

- `MINFER_OP_TIMING` — presence-checked (any value), **off by default**. Turns on
  the per-op timing above. Off, the scheduler never reads the clock and the
  timing family is absent from a scrape; on, the numbers reported change and the
  numbers computed do not (a greedy run is identical with and without it).
- `MINFER_DRAIN_MS` — how long a graceful shutdown may take, in milliseconds
  (default `30000`). A value that is not a whole number of milliseconds is
  reported and the default is used; `0` means "stop now". See below.
- `MINFER_LOG` — the server's log threshold: `off`, `error`, `warn` (default),
  `info` or `debug`. It is resolved **once at startup**; an unknown spelling
  refuses to start rather than silently picking a level. Lines are one per event
  on stderr, shaped `level=<lvl> event=<name> key=value …` (a free-form
  diagnostic keeps its text as `level=<lvl> msg="…"`). At `info` a request
  produces exactly one `request.admitted` (id, slot, queue depth) and one
  `request.finished` (id, reason, tokens, ms) line, both carrying the id the
  client's response uses. The drain produces `drain.started` / `drain.finished`,
  and a queue-full or engine rejection its own event. The startup banner and a
  command-line error are program output, not log lines, and are printed at every
  level. `MINFER_LOG=off` therefore silences the event log while the banner still
  names the listening address.

```bash
MINFER_OP_TIMING=1 ./target/release/minfer serve --n-ctx 4096 --n-slots 1 qwen2.5-0.5b-instruct-q4_0
curl -s http://127.0.0.1:8080/metrics
```

### Graceful shutdown (F8)

On `SIGINT` or `SIGTERM` the server stops accepting new work, lets the requests
already **admitted to a slot** finish, and answers the ones still queued, up to
`MINFER_DRAIN_MS`:

1. the listener is closed (a brand-new connection gets a connection error), and
   a request that arrives on an already-accepted connection gets
   `503` — it is counted in `minfer_requests_rejected_total`;
2. a job that was accepted but is still waiting in the worker's queue is answered
   `503 "server is draining"` (counted in `minfer_jobs_dropped_total` and in
   `minfer_requests_failed_total{class="unavailable_error"}`) instead of being
   abandoned when the deadline expires — see §"Slot saturation";
3. admitted responses are allowed to complete;
4. at the deadline the server logs how many requests were still in flight,
   records that count in `minfer_drain_abandoned_requests`, and exits. It never
   waits on the worker indefinitely — an SSE client that never disconnects cannot
   keep the process alive.

With no signal the server runs forever exactly as before, and the `--slots-file`
snapshot (written after every completed request) is unaffected.


```bash
./target/release/minfer serve --n-ctx 4096 --n-slots 1 qwen2.5-0.5b-instruct-q4_0
# POST /v1/chat/completions  (stream + non-stream)
# GET  /v1/models, GET /health
# GET  /metrics  (Prometheus text; see "Metrics and observability" above)
```

## Performance testing (bench)

```bash
./target/release/minfer bench -r 3 <model>        # pp512 + tg128, markdown table
./target/release/minfer bench -p 3314 -n 128 <model>  # campaign-shape pp/tg
```

`pp<P>` ingests P prompt tokens (prefill-only, generate nothing); `tg<T>`
prefills the context then decodes T tokens. `-p 0` / `-n 0` skip a test, `-r`
sets the **measured** reps, `-o csv|json` emits the same fields machine-readable,
`--n-ctx` only ever grows the auto KV sizing (`P+T+16`, clamped to the model's
context length).

Warmup is a steady-clock **budget**, not a fixed iteration count: the timed reps
start once `MINFER_BENCH_WARMUP_MS` (**default 2000 ms**) has elapsed, with at
least one warm pass. That is the doc-100/101 clock-ramp rule — an idle GPU sits
at 208 MHz and one iteration ramps nothing — so a rep count quoted across boxes
means nothing without its warmup budget.

## Verify-step gate bench (specverify)

```bash
./target/release/minfer specverify -p 512 -r 40 -o json <model>
```

Measures the batched verify-step cost `C_T(nt)` (nt = 1, 3, 5 by default) at
a fixed deep KV depth and reports the per-token amortization
`nt·C_T(1)/C_T(nt)` — the D5 speculative-decoding gate instrument (step doc
81). `-p` sets the depth, `-r` the timed reps, `MINFER_SPECVERIFY_NTS=1,3,16`
overrides the phase list, `MINFER_SPECVERIFY_NOUT=1` forces prefill-style
`n_out=1`. Warmup is `bench`'s steady-clock budget —
`MINFER_SPECVERIFY_WARMUP_MS` (**default 2000 ms**) with a floor of 3 iterations
for allocator/graph stability. Exit code is 0 whenever the measurement
completes; the PASS/FAIL verdict is in the JSON.

## GGUF tooling — convert, quantize, split (F6)

```bash
# HuggingFace Qwen2 checkpoint -> GGUF (f16, or f32 for a lossless archive)
./target/release/minfer convert /path/to/Qwen2.5-0.5B-Instruct out.gguf --outtype f16
# quantize an existing single-file GGUF (--type q4_0, q4_1, q5_0, q5_1, q8_0,
#          q4_K, q5_K, q6_K for one uniform type — llama-quantize --pure — or
#          q4_K_M, q5_K_M for llama.cpp's mixture, plus f16, f32)
./target/release/minfer quantize out.gguf out-q4_0.gguf --type q4_0
# split a single file into transport-sized parts (any type; tensor bytes copied verbatim)
./target/release/minfer split out-q4_0.gguf /tmp/parts --max-size 200M
```

`convert` reads `config.json`, `tokenizer.json`, `tokenizer_config.json` and
`model.safetensors` (single file or an `index.json` shard map) and writes the
GGUF v3 metadata the engine's **strict** loader requires: `tokenizer.ggml.model
= gpt2`, `tokenizer.ggml.pre = qwen2`, the full 256-token byte vocabulary, the
merge table, the special-token ids and `tokenizer.chat_template`. Supported
architectures: `Qwen2ForCausalLM` only. 1-D tensors stay f32 under `--outtype
f16` (llama.cpp's rule); `--outtype f32` is exact for bf16/f16 sources.

`quantize` re-encodes 2-D float weights; 1-D norms/biases keep their source
type, and `output.weight` (or a tied `token_embd.weight`) takes llama.cpp's
`OUTPUT` branch — `q6_K`, or `q8_0` when the requested type's block cannot divide
the row. Everything the plan changes is printed: the preserved tensors, the ones
the branch moved, the mixture's bumps and the demotions, plus a final file-type
histogram. A 2-D row that is not a multiple of the type a tensor was *asked* for
is **demoted** the way llama.cpp's `tensor_type_fallback` does it — a K-quant to
`q5_0`/`q5_1`/`q8_0`, a legacy target to `f16` — never copied, so an f32 source
with such a row comes back f16. The encodable targets are `q4_0`, `q4_1`, `q5_0`,
`q5_1`, `q8_0`, `q4_K`, `q5_K`, `q6_K` (one uniform type, what
`llama-quantize --pure` writes), the mixtures `q4_K_M`/`q5_K_M` (llama.cpp's
per-tensor policy, what `llama-quantize … q4_K` writes), `f16` and `f32`, and both
families are per-tensor byte-identical to `llama-quantize`'s output on the same
source ([`docs/SUPPORT-MATRIX.md`](./SUPPORT-MATRIX.md),
[`docs/GGUF-TOOLING.md`](./GGUF-TOOLING.md) §2.2). The K-quants with no encoder
here (`q2_K`, `q3_K`, `q8_K`), the `_S` ftypes and the I-quants are refused by
name.

`split` writes `{stem}-NNNNN-of-MMMMM.gguf` parts with
`split.no`/`split.count`/`split.tensors.count`; the loader reads part 0 and
merges every part into one tensor index. `--split-max-size`/`--max-size` accept
bytes or a `K`/`M`/`G` suffix, and a tensor is never split across parts.

Full contract, supported/refused sets and verification references:
[`GGUF-TOOLING.md`](./GGUF-TOOLING.md).

## Examples

```bash
# Local model
./target/release/minfer ~/models/qwen2-0.5b-q4_0.gguf "What is the capital of France?"

# Cached model by name (no full path needed)
./target/release/minfer qwen2.5-0.5b-instruct-q4_0 "Hello"

# Auto-download from Hugging Face + run (quant auto-detected, splits included)
./target/release/minfer hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-q4_0.gguf "Hello"

# Inspect GGUF metadata + key tensors
./target/release/minfer info qwen2.5-0.5b-instruct-q4_0

# List available GGUF files in a HF repo (without downloading)
./target/release/minfer download hf Qwen/Qwen2.5-0.5B-Instruct-GGUF

# Pull from Ollama and create a symlink
./target/release/minfer download ollama qwen2.5:0.5b

# List locally cached models
./target/release/minfer list
```

## Sampler pipeline and invariants (moved from `AGENTS.md`)

`sampler.rs` (#48): one `SamplerConfig` drives one pipeline — logit bias → penalties (repeat / frequency / presence, last 64 tokens) → DRY → **grammar mask (F2)** → greedy shortcut (`temp == 0`) → top-k → typical → top-p → min-p → XTC → temperature **or** mirostat v1/v2, seeded `StdRng`. Every F3 knob defaults to a no-op, so the default path is bit-identical to the pre-#48 chain (pinned by `test_default_pipeline_matches_the_pinned_pre_f3_sequence` and, through the grammar-aware entry point, by `test_default_pipeline_matches_the_pinned_pre_f2_sequence`). `SamplerConfig::validate` refuses nonsensical values at CLI startup / HTTP 400 (never clamps silently), and logit-bias token ids are checked against the vocabulary. Mirostat's `mu` is caller-owned state (`MirostatState`: one per run / session / request / batch slot); speculative decoding refuses mirostat (`--spec-draft`), because a verify round samples several rows from one shared RNG. DRY sequence breakers have two spellings that are never guessed from each other's characters: the token-id list (`--dry-sequence-breakers 198;13,2`) and llama.cpp's repeatable breaker *string* (`--dry-sequence-breaker ':'`), which `Tokenizer::resolve_sequence_breakers` maps to every overlapping token sequence once the vocabulary is loaded. A breaker that matches nothing is refused instead of skipped ([#118](https://github.com/yusiwen/minfer/issues/118)). CLI: `--temp --greedy --top-k --top-p --repeat-penalty --frequency-penalty --presence-penalty --min-p --typical --xtc-probability --xtc-threshold --dry-multiplier --dry-base --dry-allowed-length --dry-penalty-last-n --dry-sequence-breakers --dry-sequence-breaker --mirostat --mirostat-tau --mirostat-eta --mirostat-m --logit-bias --grammar --grammar-str --json-schema --json-schema-str -n --seed -t`.

**Constrained decoding (F2, [#47](https://github.com/yusiwen/minfer/issues/47)).** `src/grammar.rs` compiles a GBNF grammar (or a JSON Schema, through a generated GBNF) into one pushdown automaton — a flat program per rule, a set of `{rule, pc}` call stacks — and turns it into a per-state token bitset. The mask is applied **inside** `sample_with_config_grammar`, after DRY and before the greedy shortcut. Every stage before it only shifts logits and every stage after it only removes candidates, so a forbidden token can never be chosen; the mask consumes no RNG (mirostat/DRY are unperturbed). The compiled `Arc<Grammar>` is per request; the mutable `GrammarState` is per run, exactly like `MirostatState`. Token advancement is byte-level correct (a piece may be one byte of a multi-byte character). A token whose pending bytes can never complete to an accepted codepoint is rejected; EOG is legal only at an accepting state with no pending bytes, and **no allowed token** is a loud stop (`SampleError::NoAllowedToken`), never an arbitrary token. Unsupported GBNF or schema constructs are startup/`400` refusals, never a silent guess. The accepted subset and every refusal are catalogued in `docs/GRAMMAR-DESIGN.md`. Server: `response_format` (`json_object` / `json_schema`) plus a `grammar` extension field; the two together are a `400`. `--spec-draft` + a grammar is refused (a verify round samples several rows from one automaton state).


## Decisions governing this document

This page is the *current contract* for the CLI surface; the decisions behind the flags and behaviours
it documents are frozen in the ADR corpus:
- [ADR-0006](adr/0006-kv-format-is-a-per-engine-gate.md) — The KV storage format is a per-engine gate, not a process-wide global
- [ADR-0014](adr/0014-a-kv-session-is-a-versioned-file.md) — A KV session is a versioned, checksummed file — never a memory dump
- [ADR-0015](adr/0015-the-offload-auto-fit-takes-a-prefix.md) — The offload `auto` fit takes a prefix, not a knapsack
- [ADR-0017](adr/0017-speculative-decoding-refuses-what-it-cannot-carry.md) — Speculative decoding refuses the features its identity contract cannot carry
- [ADR-0018](adr/0018-the-grammar-mask-is-one-pipeline-stage.md) — The grammar mask is one stage inside the single sampler pipeline
- [ADR-0019](adr/0019-a-chat-template-that-cannot-render-refuses-the-load.md) — A chat template that cannot be rendered refuses the load
- [ADR-0058](adr/0058-tools-reach-the-prompt-as-the-client-wrote-them.md) — A request's tools reach the prompt as the client wrote them, and a template that drops them refuses by name
- [ADR-0057](adr/0057-a-template-file-overrides-the-gguf-and-time-enters-through-one-clock.md) — A template file overrides the GGUF copy, and time enters a render through one injected clock
- [ADR-0059](adr/0059-the-batched-worker-queues-against-a-bound-and-fails-a-lagging-run.md) — The batched worker queues against a bounded depth, and a run that makes no progress is failed rather than waited on
- [ADR-0021](adr/0021-bf16-is-round-to-nearest-even-and-1d-stays-f32.md) — bf16 is a round-to-nearest-even cast, and 1-D tensors stay f32