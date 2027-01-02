# F7 — Chat-template fidelity and tokenizer generality (design record)

Ticket: [#50](https://github.com/yusiwen/minfer/issues/50) ("[F7] Chat-template
fidelity and tokenizer generality"). This document is the **design-first**
artifact: it is committed before the implementation and states which constructs
are accepted and refused, how a refusal is detected, and the reference against
which each gate measures.

Two independent surfaces are in scope:

1. `src/template.rs` — render the model's own `tokenizer.chat_template` instead
   of silently falling back to a generic ChatML rendering.
2. `src/tokenizer.rs` — make `tokenizer.ggml.pre` authoritative, generalize the
   pre-tokenization rules, and replace the silent `unwrap_or(0)` byte fallback
   with a loud, checked one.

## 1. Why the fallback existed

`render_messages` / `render_template` compiled the GGUF template into
`minijinja` and, on **any** failure (invalid syntax or a render error), printed
a warning and returned `fallback_chatml_messages`. For Qwen3 that path is
always taken: its template uses Python string-method syntax
(`message.content.split('</think>')[-1].lstrip('\n')`,
`.rstrip('\n')`, `reasoning_content.strip('\n')`) and minijinja 2.21.0 exposes no
`str` methods; it expects Jinja filters (`|split`, `|replace`) instead. The
recorded root cause is `docs/QWEN3-SUPPORT-PLAN.md` §5 gotcha #9. The
consequence was silent: the template's think-block extraction, tool-call
formatting, multi-step-tool collapse and `enable_thinking` handling were lost,
and the caller could not tell that a different prompt had been rendered.

Two further silent paths existed: `Environment::add_template` failing on a
syntax error, and callers passing `""` for a missing template, which renders the
**empty string** rather than ChatML.

## 2. Templates — accepted, refused, detected

### 2.1 Closing the minijinja gap: option (a), the extension point

`minijinja` 2.21.0 provides `Environment::set_unknown_method_callback`, whose
own documentation names this exact use case ("increase the compatibility with
Jinja2 templates that might call Python methods"). On top of it, we implement
the Python `str` methods the transformer chat templates in the wild use.

Rejected alternatives, recorded:

* **(b) upgrade minijinja.** 2.21.0 is the version this tree pins and it provides
  the hook, so no upgrade is required. A bump would not by itself give Python
  semantics (`str.split` is not `|split`, and Python's `lstrip` takes a *set* of
  characters); bumping an unrelated dependency for a feature the pinned version
  already exposes is scope the ticket does not need.
* **(c) mix.** Not needed.
* **`minijinja-contrib`'s `pycompat`** implements the same hook, but it is a new
  dependency and a superset with its own edge semantics; the engine's
  dependency set stays as it is (see `AGENTS.md` → Dependencies).

### 2.2 Accepted constructs

Everything minijinja already renders, plus the string methods below. The
Qwen2.5/Qwen3 templates exercise: `{%- if/elif/else %}`, `{% for %}` with
`loop.first/index/index0/last`, `{% set %}`, `namespace()`,
`range(start, stop, step)` with a negative step, `messages[i]` including a
negative index (`messages[loop.index0 - 1]`), `x in message.content`,
`|length`, `|tojson`, `is defined`, `is none`, `is string`, `+`/`~` string
concatenation, arithmetic/comparison expressions, and whitespace control.

Python `str` methods implemented by the callback (Python semantics, not Jinja
filter semantics; the reference is CPython):

| Method | Notes |
|---|---|
| `strip`, `lstrip`, `rstrip` | optional argument is a **set** of characters, not a prefix/suffix |
| `split`, `rsplit` | `sep` optional (whitespace runs when absent), `maxsplit` |
| `startswith`, `endswith` | string or sequence of strings |
| `replace` | `old`, `new`, optional `count` |
| `lower`, `upper`, `title`, `capitalize` | |
| `join` | sequence of strings |
| `find`, `rfind`, `count` | substring, optional `start`/`end` |
| `splitlines` | CPython's line-boundary set (`\n`, `\r`, `\r\n`, `\v`, `\f`, `\x1c`-`\x1e`, `\x85`, `\u{2028}`, `\u{2029}`), optional `keepends` |
| `ljust`, `rjust` | width plus one fill character; a longer fill is an error, as in CPython |

**Two methods stay refused on purpose (#603).** `encode` returns `bytes`, which a
chat template cannot concatenate into a prompt, and `format` needs CPython's
format-spec mini-language (`{}`, `{0}`, `{:>5}`, `{!r}`), which is a subsystem
rather than a method. Both are refused **by name**, exactly like any other
unimplemented construct, so a template that needs one produces a loud error
instead of a silently mangled prompt. `unknown_str_method_is_reported_as_unsupported`
pins that, and `format` is the construct the refusal gate itself names. A model
whose template requires either is a bug report, not a reason to grow the subset.

`raise_exception(message)` is registered as a function, so a template that
refuses its own input (many published templates do) surfaces its message instead
of an "unknown function" error. Slices with a step (`messages[::-1]`) are
minijinja syntax and need no extension; the current Qwen3 template uses them.

### 2.3 Refused, and how the refusal is detected

A template is **refused loudly**, never silently re-rendered as ChatML, when:

1. `Environment::add_template` fails: syntax error, unknown filter or test, a
   construct minijinja does not parse. The error carries the template line.
2. Rendering fails: an unknown method (the callback returns
   `ErrorKind::UnknownMethod` for anything outside the table above), a value of
   the wrong type, or an undefined value in a position that requires one.
3. A `strftime_now` directive outside the documented subset (`%Y %y %m %d %H %M
   %S %F %T %%`) is refused by name. A literal `%Q` in a prompt would be a silently
   wrong prompt, so an unknown directive is an error, never an echo.

The refusal text names the construct and the line, e.g.

```
chat template error — unsupported template construct: unsupported Python str
method `format` (template line 41); minfer refuses to fall back to a generic
ChatML prompt. Supported Python str methods: capitalize, count, endswith, find,
join, lower, ljust, lstrip, replace, rfind, rjust, rsplit, rstrip, split,
splitlines, startswith, strip, title, upper.
```

`render_messages` / `render_template` / `format_single` therefore return
`Result<_, TemplateError>`, and `TemplateError::message()` is what the callers
print. The template is also validated **once at load** (`template::validate`), so
the CLI fails before inference and `serve` refuses to start with an unrenderable
template rather than returning 500 per request. A per-request render error is
still mapped to HTTP 400 defensively.

### 2.4 What happens to callers that relied on the fallback

ChatML is kept for exactly one case, and that case is not silent: a GGUF with
**no** `tokenizer.chat_template` at all (`Option::None`). There is no
model-specific format to lose, the startup path prints a one-line notice, and
`docs/USAGE.md` documents it. Every other caller now sees the refusal:

* CLI (`crates/minfer-cli/src/main.rs`): the template is resolved and validated at
  load, so a failure prints `Error: …` on stderr and exits 1. A GGUF with **no**
  template renders the same ChatML the other paths render; the single-turn path used
  to print the notice and pass the raw prompt through
  ([#596](https://github.com/yusiwen/minfer/issues/596)).
* `serve` / `viz` / batch: validated at load → startup refuses; a render error
  at request time is a `400 invalid_request` carrying the message text.
* `conversation.rs`: propagates the error instead of a wrong delta.
* Callers that passed `""` for a missing template (`unwrap_or("")`) are fixed —
  they used to render an empty prompt, which is neither ChatML nor the model's
  template.

### 2.5 Reference and fixtures

The reference rendering is produced by **transformers 5.17.0**
(`AutoTokenizer.apply_chat_template(..., tokenize=False)`): Python `jinja2` with
the model's own `chat_template` from its `tokenizer_config.json`, fetched from the
Hugging Face Hub. That generator is `/tmp` tooling kept out of the tree; its
output is committed as JSON fixtures under `tests/fixtures/chat/`, with the
provenance (model id, template source, generator command, date) inside each file.
The engine is never its own reference. A template that reads the clock
(`strftime_now`) would make the fixture a daily diff, so the Llama 3.1/3.2 fixture
records the instant it was rendered at (`clock_unix`). **Every** gate over it
renders at that same instant through one helper (`render_fixture_case`), the
committed-template gate and the GGUF gate alike, so a new gate cannot pick the
wall clock by accident ([#761](https://github.com/yusiwen/minfer/issues/761)). A
fixture whose template reads the clock but records no `clock_unix` fails the
provenance check by name.

Two fixtures are the exception that must be reproducible, and both are generated
by committed scripts. `scripts/gen_chat_fixtures.py` writes the **`str`-method
semantics** file and the **`tojson`** file from CPython: `--check` compares, and
the gate asserts the method set **equals** `SUPPORTED_STR_METHODS`, because a
plain count floor could not catch a method being removed (ADR-0057).
`scripts/gen_tools_fixture.py` writes the **tools** reference from transformers
against the same template text. Its `--check` re-renders, but it needs
`transformers`, which the devShell does not carry, so it is a regeneration tool
and the committed bytes are what CI gates (#597).

Cases per model: single user + generation prompt, system + user, a multi-turn
conversation with and without `add_generation_prompt`, a `<think>`-reasoning
assistant turn (the construct that motivated the ticket), and a Unicode/`\n`
payload.

### 2.6 Where the template comes from, and where time comes from

One resolver decides the template: `template::resolve_template(embedded,
override_text)`, where `override_text` is what `template::load_template_file`
read and validated. The split is deliberate: the file half needs no GGUF, so it
runs **before the model loads**; a missing or unrenderable `--chat-template` then
costs a file read and exits 1, instead of loading a 0.6B-weight model first
(#601). The resolver still re-validates whichever copy wins, so no caller can
skip the check. A `--chat-template <FILE>` override wins over the GGUF's copy, so
all four entry points (`run`, `--cnv`, `serve`, `viz`) refuse the same text at the
same moment. The two refusals are distinct on purpose: a file that cannot be
read, is empty, or cannot render names the **file** (`chat template error — template file: <path>:
…`), while an embedded template keeps its construct-and-line refusal. Both are a
non-zero exit on every entry point, with `serve`/`viz` included since #601.
`--chat-template` together with `--no-template` is a startup error naming both
flags: the run would carry two contradictory instructions about the prompt, and
silently preferring one is the class of bug this contract exists to remove.
ADR-0057.

The no-template case is announced, and the announcement is a value rather than an
inline `if`: `template::startup_template` returns the text **and** `announce_chatml`,
and `template::CHATML_NOTICE` is the one wording all four entry points print
(#602). The single-turn path gets the same pair from `render_single_turn`, so a
notice can never describe a prompt the render did not produce.

### 2.7 A request's tools reach the prompt as the client wrote them

`template::render_messages_opt_with_tools` is the one entry point that carries a
request's `tools` into the template. `render_messages` / `render_messages_opt` are
its `tools = None` form, the pinned `none` every tools-free gate renders, so 28
byte-for-byte cases are unchanged. Three properties make the bytes the client's
rather than the engine's (ADR-0058):

- **The array is carried, not modelled.** `template::ToolJson`
  (`src/template/tool_json.rs`) is an order-preserving JSON value: serde's
  `MapAccess` yields entries in document order, and both `Serialize` (what
  `| tojson` consumes) and the accessors walk that order. A typed tool struct would
  drop an unknown key and change the prompt.
- **`tojson` is CPython's `json.dumps`.** The `json` feature of minijinja is off in
  this build, so the filter is registered by the engine: separators `", "`/`": "`,
  `ensure_ascii=False`, no HTML escaping (`<`, `>`, `&`, `'` stay as written),
  `indent` honoured, any other keyword refused by name. minijinja's builtin was both
  compact and HTML-escaping, so it cannot be the reference.
- **Order survives the template engine.** `minijinja`'s `preserve_order` feature is
  enabled, because its `ValueMap` is otherwise a `BTreeMap`. `serde_json`'s matching
  feature is deliberately **not** enabled: it is process-wide, and the
  JSON-Schema→GBNF compiler iterates a schema's map, so the grammar would move with
  a render-only decision (measured: four grammar gates, one on a legal JSON object).

A template that renders the **same bytes** with and without `tools` refuses by name
(`TemplateError { kind: "tools not rendered" }`, a `400` on `serve`): the definitions
reached nothing, so a `200` would claim a capability the prompt never described. The
check renders both passes at one fixed instant, so a `strftime_now` template cannot
look tools-sensitive. It covers the ChatML fallback too, and that arm's message says
so because the fallback has no tool format at all.

On the wire: `tools` is the OpenAI array (validated per index — object, `type ==
"function"`, a non-empty `function.name`, everything else passed through), and
`tool_choice` is honoured only where a prompt can express it: absent or `auto`
renders, `"none"` renders without them, and `"required"` or a forced function is a
`400` naming the missing extraction. Tool-call extraction from the model's output is
a separate increment, tracked as such (#597). A message's own JSON (`tool_calls`, the
client's key order) is §2.8, and parsing the output block back into
`message.tool_calls` is [#614](https://github.com/yusiwen/minfer/issues/614).

`strftime_now(fmt)` is registered against the environment's **injected clock**.
Production passes UTC now; every test passes a fixed clock, so no gate reads the
wall clock, including the `#[ignore]`d GGUF gate, which renders at its fixture's
`clock_unix` ([#761](https://github.com/yusiwen/minfer/issues/761)). The directive
subset is `%Y %y %m %d %H %M %S %F %T %%`, and anything else is refused by name
(§2.3). A clock-dependent template is non-deterministic for the incremental
renderer, which already handles that: the two-pass diff reports
`prefix_matched = false` and the caller re-renders the whole history
(`CLI-CONVERSATION-PLAN.md` §5.4).

### 2.8 A request message reaches the prompt as the client wrote it (#613, ADR-0062)

`template::render_messages_opt_with_tools_raw` is the server's entry point and the only one whose
messages are the client's own objects. The three `(role, content)` functions are adapters for the
CLI, the conversation session and the single-turn path; they build exactly the object this engine
has always emitted, so nothing about those paths moved. The request's array is
`Vec<template::ToolJson>`, which gives three properties:

- **`tool_calls` reaches the template.** A replayed assistant turn renders through the model
  template's own replay branch, Qwen2.5's `<tool_call>` block, byte for byte against
  transformers. Its `content` is normally `null`, and the branch tolerates that.
- **The client's key order survives.** The object is serialized once through the same
  `Value::from_serialize` path `tools` uses, so `{"role": …, "content": …}` and `{"content": …, "role": …}`
  come out as written. `serde_json`'s `preserve_order` stays off (ADR-0058 decision 3).
- **Unknown keys pass through.** `name`, `tool_call_id` and vendor extensions are the template's
  to read or ignore; the engine does not police what the prompt may reference.

Validation follows the page's "refuse by name, never drop" rule. `role` must be known, `content`
must be a string (or `null` or absent), and a `tool_calls` array must be non-empty with OpenAI's
shape: `{id, type: "function", function: {name, arguments}}`, where `arguments` is a JSON
**string**, because the template echoes it through `tojson`. Anything else is a `400` naming
`messages[i].tool_calls[j]`. `tool_calls: []` is refused like `tools: []`.

A call that would reach nothing refuses too. The check is the tools check applied to
`tool_calls`: render the conversation as given, then render it with every `tool_calls` key
stripped. Equal bytes mean the call reached nothing, so a template without the replay branch (and
the ChatML fallback, which has no tool format) answers a `400` (`tool calls not rendered`) naming
the cause. A stripped render that fails outright counts as "the template depends on the call"
(Qwen2.5 concatenates `message.content`, which is null for a call-only turn). The check is scoped
to `tool_calls`: an unknown vendor key a template ignores is not a refusal. Parsing the model's
output back into `choices[].message.tool_calls` remains the separate increment
([#614](https://github.com/yusiwen/minfer/issues/614)).

### 2.9 A completion's tool call is extracted (#614/#699, ADR-0063/ADR-0066)

`crates/minfer-cli/src/server/toolcall.rs` is the request carrier's mirror image. Both response paths run the
completion through one parser, so the serial and batched engines share it:

- **The parser is incremental.** `feed` holds back a suffix that could still become the
  format row's open literal, parses the block only once its JSON value is complete, and never
  splits on the close literal with `str::find`, because the arguments may contain that literal
  inside a string.
- **The arguments are the model's bytes.** A JSON object is carried as its own source slice
  (`serde_json`'s `raw_value`; whitespace and key order included), a JSON string is decoded. The
  row names the object's `name` and arguments keys (Llama 3.1's is `parameters`), so the bytes are
  read from the right field rather than re-encoded.
- **The response is OpenAI's shape.** `message.tool_calls` (a synthesised `call_…` id,
  `type: "function"`, name, arguments) and `finish_reason: "tool_calls"`; `content` is the text
  outside the blocks. A block whose arguments were cut off is a named `400`, never half a call
  in `content`.
- **Streaming reuses the mapping.** A call is a `delta.tool_calls` start chunk plus one
  arguments fragment; content keeps streaming. `types::chunks_for_tool_event` is shared by the
  handler and the differential test that folds the deltas back into the non-streaming message.
- **`tool_choice: "required"` and a forced function are enforced**, not accepted-and-ignored: a
  GBNF built from the schema compiler's `j-object` rules wrapped in the model's own call syntax
  fixes or enumerates the name. The syntax is one **format-table row**
  (`crates/minfer-cli/src/server/toolcall/format.rs`, ADR-0066): the parser and the grammar read the same row, so
  the call the constraint produces is the call the parser extracts. Detection scans the template's
  source for the row's anchors (Jinja comments stripped); parsing falls back to the Qwen row when
  none matches. The `tool_choice` boundaries are named `400`s: a template the table does not
  recognise, a recognised row with no grammar shape yet, a combination with `grammar`/a non-text
  `response_format`, the speculative engine, or a forced name that is not offered.

The table ships six rows:

- Qwen2/Qwen3: `<tool_call>`, one JSON object then a literal close;
- Mistral Nemo/Magistral: `[TOOL_CALLS]` holding a JSON array; EOS ends it;
- Ministral 3: `[TOOL_CALLS]name[ARGS]{…}`; the name is the anchor text before `[ARGS]` and the
  JSON value after it is the arguments; the next `[TOOL_CALLS]` or EOS ends the call;
- Llama 3.1: `<|python_tag|>` then one JSON object per call, with `parameters` as the arguments
  key; the next tag, an optional `;` or EOS ends it;
- Qwen3.5: `<tool_call>` + `<function=NAME>` with `<parameter=KEY>VALUE</parameter>` entries; the
  values are text and are serialized to JSON, and its `tool_choice` grammar is the XML one;
- Gemma 4: `<|tool_call>call:NAME{…}<tool_call|>`; the body is lenient JSON (unquoted keys and
  `<|"|>` strings) parsed into a value and serialized, and its `tool_choice` grammar is the
  dialect one.

A family is a row plus a block shape, not a parser branch. The `tool_choice` grammar wraps the
row's literals around the **selected tool's `parameters` schema**, compiled by the schema compiler
into a per-tool `args-i` rule (ADR-0070). Qwen3.5's XML shape has its own flat-scalar
`<parameter=…>` builder (ADR-0071), and Gemma 4's dialect shape its own `call:NAME{…}` builder
(ADR-0073). The references are transformers 5.17.0's `chat_parsing.parse_response` over
`tests/fixtures/chat/parse_qwen2.5.json` (12 cases, its released Qwen template),
`parse_mistral_nemo.json` (7 cases), `parse_ministral3.json` (6 cases), `parse_llama31.json` (8
cases; transformers ships no Mistral/Ministral/Llama template, so those three record an authored
one and name llama.cpp's parser as the second oracle), `parse_qwen35.json` (7 cases, its released
`qwen3_5` fallback) and `parse_gemma4.json` (7 cases, its released `gemma4` fallback). Two
divergences are recorded: the Qwen reference splits at the first `</tool_call>` inside a string and
refuses, while this parser scans the JSON value and accepts; the Qwen3.5 reference returns `{}` for
a truncated `<parameter>`, while this parser refuses it by name (#708).

## 3. Tokenizer — accepted, refused, detected

### 3.0 The engine comes first: `tokenizer.ggml.model` (#132 S4, 2026-10-15/16; ADR-0045–ADR-0052)

`tokenizer.ggml.pre` answers "which rule" only for the engine the file already selected.
`TokenizerModel::from_gguf` reads `tokenizer.ggml.model` and selects the engine; the accepted
values are in the table below:

| value | engine | driven by | `pre` used? | accepted |
|---|---|---|---|---|
| `gpt2` | byte-level BPE | `tokenizer.ggml.merges` ranks + byte-level characters | yes — §3.1 | **yes** |
| `llama` | SentencePiece | `tokenizer.ggml.scores` + `▁` (U+2581) escaping + `<0xXX>` byte tokens | no | **yes** |
| `bert` | WordPiece | greedy longest match over `▁`-prefixed words + `<unk>`; BertNormalizer options | no | **yes** |
| `t5` | unigram | the file's **precompiled charsmap** (XCDA), whitespace flags, then a score-weighted Viterbi over a vocabulary trie, one `<unk>` per unmatched run | no | **yes** |
| `gemma4` | BPE over **raw UTF-8** | the merge ranks, with spaces escaped to `▁` first, a newline-run rule (**from the model value**, the key is absent), the all-newline-piece shortcut and `<0xXX>` byte fallback | derived from the model | **yes** |
| `rwkv` | greedy trie match | the vocabulary's **decoded bytes** (`\xNN` escapes), longest match first; one `<unk>` per unmatched byte | no | **yes** |
| `plamo2` | backward DP | the file's **`scores`**: maximize the summed score, one codepoint of fallback emitting `<0xXX>` byte tokens | — | **yes** |
| `none` / `no_vocab` | — (no vocabulary) | `tokenizer.ggml.vocab_size` placeholder tokens; every text↔id path is a **named refusal** through `encode_checked`/`decode_checked` | — | — |
| `hybriddna` | BPE + a DNA rule | the `gpt2` engine, except that `<dna>`…`</dna>` is upper-cased and cut into 6-byte k-mers of tokens carrying a reserved U+E000 suffix (`<oov>`, tail padded with `A`) | the file's `pre` | **yes** |
| `whitespace` | byte-level BPE (the `gpt2` engine) | the `gpt2` merge ranks + byte-level characters; the `whitespace` pre rule cuts on whitespace and drops it | yes — §3.1 | **yes** |
| anything else | — | — | — | refused, **naming the value** |

SentencePiece (from llama.cpp's session, `llama-vocab.cpp:114`) works as follows. Symbols are
UTF-8 characters of the `▁`-escaped text. Every adjacent pair whose concatenation is a vocabulary
entry is queued with that entry's **score**; the highest score merges first, and a pair whose
sides changed since it was queued is stale and skipped. The final walk emits a vocabulary entry
where it can, re-splits through the recorded pair where it cannot, and otherwise emits one
`<0xXX>` byte token per byte. `add_space_prefix` (default `true` for SPM, overridden by
`tokenizer.ggml.add_space_prefix`) prefixes the first raw-text segment and every segment after a
special token; a special token resets that state.

**WordPiece** (llama.cpp's WPM, `llama-vocab.cpp:777`) preprocesses BERT's way
(`llama-vocab.cpp:827`): whitespace ends a word; `\p{C}` is dropped; with `strip_accents`, the
text is NFD-decomposed and its **`\p{Mn}`** marks are dropped; with `lowercase`, every code point
is lowercased; and `\p{P}`, an ASCII symbol or a Chinese character becomes a word of its own.
Each word then gets the phantom `▁` prefix and is
segmented by greedy longest match; a word that cannot be fully matched emits one `<unk>`.
`tokenizer.ggml.normalizer.lowercase` and `.strip_accents` both default to **`true`**
(`llama-vocab.h:83`), with `strip_accents` following `lowercase`. The engine reads no
merges and no scores, and requires the `<unk>` role. ADR-0046 records why the reference for
this engine is HuggingFace's `tokenizers` (the GGUF's vocabulary is that file's vocabulary,
rewritten in place with the same ids) and the two llama.cpp divergences that follow from its
1:1 "NFD" and its `\p{M}` accent test.

**Unigram** (`llama-vocab.cpp:963`/`:1071`) is the fourth. The file's
`tokenizer.ggml.precompiled_charsmap` (the XCDA-compressed normalizer SentencePiece compiled)
rewrites prefixes before anything else. `add_space_prefix` and `remove_extra_whitespaces` decide
where the `▁` markers go, and a Viterbi walk over the vocabulary trie (every entry that starts at
a code-point boundary, weighted by `tokenizer.ggml.scores`) picks the highest-scoring
segmentation. The unknown token is at `min_score - 10` for input nothing covers. Its reference is
the model's own SentencePiece model, not llama.cpp and not HuggingFace's `tokenizer.json`;
ADR-0047 records why, with the 11-entry whitespace divergence HF's Metaspace rendering has.

**gemma4** is the `gpt2` merge loop with three changes: no byte-to-unicode step (the merge
lookup runs on raw UTF-8); the normalizer replaces spaces with `▁` before the split; and the rule
itself, newline runs, is **derived from the model value** because the file carries no
`tokenizer.ggml.pre` (ADR-0048). A piece that is nothing but newlines and is itself a vocabulary
entry is emitted whole, and the fallback is one `<0xXX>` byte token per byte.

**hybriddna** is not a new algorithm: llama.cpp maps it to the BPE type alongside `gpt2` and only swaps
the session. Inside `<dna>`…`</dna>` the ASCII letters are upper-cased and the content is cut into
6-**byte** k-mers, each looked up as a token whose spelling carries a reserved U+E000 suffix (the
suffix keeps the k-mer `CCCCCC` distinct from the base vocabulary's `CCCCCC`). A k-mer that is not
in the vocabulary (a non-ACGT base, a split multi-byte character) becomes `<oov>`; a tail shorter
than six bytes is padded with `A`; and a block with no closing tag emits the opening tag and its
k-mers and stops. Everything outside the tags is the `gpt2` engine, `pre` rule included, and the
marker is erased from the decoded side at load so detokenization yields the bare DNA sequence
(ADR-0051).

**plamo2** is the first engine whose *objective* comes from the file. The vocabulary carries
`tokenizer.ggml.scores` and no merges, and encoding is a backward DP over codepoints that maximizes
the summed score: a shorter segmentation can beat a longer piece, and a tie goes to the longest
candidate (a strict `<`). For a codepoint that no piece covers, the fallback is one `<0xXX>` byte
token per UTF-8 byte, never `<unk>`; a leading BOM is stripped, and the `pre` key does not
participate (ADR-0050). llama.cpp indexes the candidate set with a suffix automaton; the direct
trie walk is measured equivalent to it on the corpus, 160 000 random strings and eight constructed
state-collapse cases, which is recorded as an observation rather than a proof.

**rwkv** is the first engine whose entries do not stand for themselves: the vocabulary is
escaped (`\xNN`, `\t`, `\n`, `\r`), so the trie holds the **decoded bytes** (many of them not valid
UTF-8), and encoding is a greedy longest match over it, with one `<unk>` per unmatched byte. There
are no merges, no scores and no `pre` rule, and the unknown role is required only when some byte
value starts no entry (ADR-0049).

`Tokenizer::pre` is therefore `Option<PreTokenizer>`: `None` means the engine has no
pre-tokenization rule, and `applies_nfc()` is then `false`. The SPM and WordPiece families
accepted here declare no *NFC* normalizer (ADR-0044), and WordPiece's own normalizer is NFD based.

### 3.1 `tokenizer.ggml.pre` is authoritative

The pre-tokenizer was a single hardcoded regex, and it was subtly wrong: it lacked a `(?!\S)` arm
(so `a  b` grouped the two interior spaces instead of splitting off the first) and a `\s*[\r\n]+`
arm. The rules now come from `tokenizer.ggml.pre`:

| `pre` value (aliases) | Rule | Reference pattern | Oracle | Input normalizer |
|---|---|---|---|---|
| `qwen2` (`deepseek-r1-qwen`) | Qwen2/Qwen2.5/Qwen3 | `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)\|[^\r\n\p{L}\p{N}]?\p{L}+\|\p{N}\| ?[^\s\p{L}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` | the families' `tokenizer.json` `Split` | **NFC** |
| `qwen35` | Qwen3.5 (letter runs also consume `\p{M}`) | same, with `[\p{L}\p{M}]+` and `[^\s\p{L}\p{M}\p{N}]` | Qwen3.5's `tokenizer.json` | **NFC** |
| `llama-bpe` (`llama3`, `llama-v3`), plus `falcon3`, `falcon-h1`, `pixtral`, `midm-2.0`, `jina-v5-nano` and `lfm2` | Llama 3.x (#132 S3, 2026-10-15), with `ignore_merges` | same as `qwen2`, with `\p{N}{1,3}` in place of `\p{N}` — digits group **three at a time** | llama.cpp pre-type `LLAMA_VOCAB_PRE_TYPE_LLAMA3` (`llama-vocab.cpp:2286-2298` at `c479922ac`); `lfm2`'s pattern verified byte-identical on `LiquidAI/LFM2-1.2B@40f3da0d` | none (`"normalizer": null`) |
| `smaug-bpe`, `dbrx` | Llama 3.x pattern **without** `ignore_merges` (#727) | same as `llama-bpe` | llama.cpp's DBRX/SMAUG regex (`:302-307` at `c479922ac`, "same as llama3"); neither value's switch sets the flag (`:2393`/`:2396`) | none |
| `jina-v1-en`, plus `mpt`, `olmo`, `jais`, `trillion`, `granite-docling` | plain GPT-2 (#132 S3, 2026-10-17; #727) | `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)\| ?\p{L}+\| ?\p{N}+\| ?[^\s\p{L}\p{N}]+ \| \s+(?!\S)` | llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GPT2` regex group (`:372-380` at `c479922ac`); rule-equivalence unit test against `jina-v1-en` over the shared corpus — no id fixture yet (§3.4) | none |
| `gemma4` | newline runs, **derived from the model value** (#132 S4) | `[^\n]+\|[\n]+` | ADR-0048 | none |
| `whitespace` | whitespace cut and **dropped** (#132 S4) | `\s+` | llama.cpp #18756, ADR-0053 | none (lower-casing off) |

A `pre` value therefore answers two questions: which pattern splits the text, and whether the
input is normalized first. Both come from the family's reference `tokenizer.json`, because the
GGUF carries no normalizer field (#564, ADR-0044); §3.6 describes the mechanism.

Every other value, **including a missing key**, is a refused load: `Tokenizer::load` returns `Err`
naming the value and the supported set. A guess here is exactly the "wrong split" the ticket
forbids.

Rows that share one pattern are aliases, not variants: `mpt`/`olmo`/`jais`/`trillion`/
`granite-docling` use the pattern llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GPT2` group uses, so they
resolve to `jina-v1-en`'s rule. `smaug-bpe`/`dbrx` use the llama3 pattern with the merge shortcut
**off**; they are *not* folded into `llama-bpe`, because `ignore_merges` is a separate flag there
and the whole-piece path differs. The GPT-2 rule itself is `jina-v1-en` (ADR-0054): GPT-2's
`tokenizer.json` carries no `Split` pattern (its pre-tokenizer is a bare `ByteLevel`), so the
rule's oracle is llama.cpp's splitter plus the rule-equivalence unit test, not a transformers
fixture.

The splitter is hand-written (a port of llama.cpp's
`unicode_regex_split_custom_qwen2` / `_qwen35` / `_llama3` / `_gpt2`) rather than a `regex` crate
pattern, for two reasons. The Rust `regex` crate has **no lookahead**, so `(?!\S)` cannot be
expressed; and a hand-written splitter makes the byte spans explicit, which is what the byte-level
BPE and the grammar mask (F2) consume.

**Divergence, recorded (`llama-bpe`).** llama.cpp sets `ignore_merges` for this
pre-type (`src/llama-vocab.cpp:2155`), and its BPE returns a piece unchanged when
the piece *is* a vocabulary entry (`src/llama-vocab.cpp:627`). minfer removed that
shortcut in F7 and always merges, which is what HuggingFace does and what the
`tokenizer.json` declares. On the committed 52-entry corpus the two references agree
byte for byte (measured 2026-10-15 with `llama-tokenize` on the same GGUF, 52/52),
so the divergence class is narrow: a pre-tokenized piece that is a vocabulary
entry **unreachable through merges**.

### 3.2 Special and added tokens (#132 S2, 2026-10-15)

The special-token set is **what the file declares**, and nothing is inferred from
a token's name (ADR-0043):

* `tokenizer.ggml.token_type` **2 (UNKNOWN), 3 (CONTROL) or 4 (USER_DEFINED)** —
  llama.cpp's special-token cache predicate
  (`src/llama-vocab.cpp:3012`, `CONTROL | USER_DEFINED | UNKNOWN`);
* every id a declared role names, over the key table `SPECIAL_ROLE_KEYS` in
  `src/tokenizer.rs`, transcribed from llama.cpp's role list
  (`src/llama-arch.cpp:382-406`, deprecated `prefix`/`suffix`/`middle` aliases
  included). A role is a declaration: the token matches as one id even when its
  type says NORMAL.

Matching is unchanged: earliest position wins, the longest text wins at the same position, and
matching runs before BPE. So Qwen's `<|im_start|>` (type 3 in every Qwen GGUF) and DeepSeek-R1's
`<｜User｜>`/`<think>` (type 3/4) stay single tokens.

**The name hardcode is gone.** Special-token matching used to add
`<|im_start|>`, `<|im_end|>` and any EOS text starting with `<`, whether or not
the vocabulary contained them. On `unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF`
(Q4_K_M, probed 2026-10-15), the vocabulary has **neither** name, so `<|im_start|>`
was mapped to id `0` and `<|im_end|>` to the EOS token `151643`: two literal strings
tokenized as tokens the model never had. Now they are ordinary text, which is also
what llama.cpp does: it forces its name list upward only when the role is *not*
declared, and it never invents a token. minfer does not port that name list; a
converter that leaves a chat token type NORMAL gets llama.cpp's BPE split there too.

**Divergence, deliberate.** For a token the file declares a role for *and* types
NORMAL, minfer matches it (the declaration wins) while llama.cpp splits it (the
type wins unless the name is in its list). The declaration is the data; the record
of that choice, with the rejected alternatives, is ADR-0043.

### 3.3 Byte fallback replaces the silent id 0

`bpe_encode` used to emit token id `0` for any piece it could not look up, a silent
corruption. It now walks the piece byte by byte and emits the corresponding
single-byte token (byte-level BPE maps every UTF-8 byte to a Unicode codepoint whose
token exists in the vocabulary). `Tokenizer::load` verifies that **all 256** byte
tokens exist and refuses the load when they do not, so the fallback cannot silently
degrade; a lookup that still fails is an invariant violation that aborts with the
byte value.

### 3.4 Not covered (documented, refused, or a follow-up)

* **NFC normalization** — *now applied* (F7's accepted gap, closed by
  [#132](https://github.com/yusiwen/minfer/issues/132) S1 on 2026-10-14); see §3.6.
* **`none` / `no_vocab`** — a **vocabulary-less** model type (llama.cpp creates
  `tokenizer.ggml.vocab_size` dummy tokens and its `tokenize` aborts), so it is a
  product decision rather than a tokenizer to port (ADR-0052).
* **llama.cpp's name-based special-token override** (its `</s>`, `<|tool_response>`
  and friends are forced to CONTROL whatever the file says): deliberately not
  implemented (ADR-0043). A text containing one of those names therefore
  tokenizes as text on minfer and as a control on llama.cpp, recorded in
  ADR-0048 with the warning llama.cpp itself prints for the gemma4 artifact.
* **BERT's `clean_text`** (dropping control characters and normalizing whitespace
  before the word split): not implemented, and no artifact in the gate
  distinguishes it; recorded in ADR-0046 rather than written blind.
* **The pre-types not in §3.1**: the multi-regex ones (`default`, `deepseek-llm`,
  `deepseek-coder`, `deepseek-v3`, `falcon`, `starcoder`, `refact`, `tekken`, …) and
  values llama.cpp maps to a rule other than the one their name suggests are refused
  by name at load. Each needs its own pattern check and its own pair of fixtures;
  llama.cpp maps several of them onto the same pre-type with an *adapted* regex, which
  is exactly why the value, not the family, is what gets accepted. `jina-v2-en` is not
  a value in the pinned llama.cpp at all, so it needs a reference first (ADR-0054's
  residual).
* **`byte_encode = false`** SPM-style BPE (`whitespace` pre-tokenizer) and the
  `<0xXX>` byte fallback for it: refused by name at load.

### 3.5 Findings recorded while implementing

Two of them changed the implementation and one changed the reference:

* **The whole-piece BPE shortcut was wrong.** The encoder used to return a
  single id when the whole pre-tokenized piece was in the vocabulary, skipping
  the merge loop. A vocabulary entry is not necessarily reachable through
  merges: Qwen3.5's vocabulary holds the Devanagari cluster `क्` + `ष` as one
  token with no rank producing it, and the reference splits it. The shortcut is
  gone (llama.cpp gates its equivalent on `tokenizer_ignore_merges`, which none
  of the Qwen rules set), and the synthetic unit fixtures now supply the merge
  ranks a real byte-level vocabulary has.
* **The Qwen3.5 GGUF's tokenizer is a different revision than the published
  `tokenizer.json`** (248 320 vs 248 044 tokens; the Devanagari merge ranks
  differ). The artifact the engine loads is therefore the only honest reference
  for token ids, so that fixture is generated by **llama.cpp** `llama-tokenize`
  on the same GGUF, while the pre-tokenizer *rule* stays gated against the
  `tokenizer.json` pattern. For Qwen2.5/Qwen3 the two references agree on all 52
  corpus entries, and the committed fixtures use transformers.
* **Load-time invariants replace silent degradation.** `Tokenizer::load` now
  refuses a `tokenizer.ggml.model` that is not `gpt2`, an empty merge table, and
  a vocabulary missing any of the 256 byte tokens. Each of those used to turn
  into quietly wrong ids (the last one via `unwrap_or(0)`).

### 3.6 Input normalization: NFC where the family declares it (#132 S1, 2026-10-15; ADR-0044)

Whether the input is normalized is a property of the **pre-tokenizer rule**, because that is
where the reference `tokenizer.json` declares it and the GGUF carries no normalizer field.
`PreTokenizer::applies_nfc()` answers it, and `Tokenizer::encode` / `Tokenizer::encode_raw` go
through one `normalized()` seam that consults it. `qwen2`/`qwen35` declare
`"normalizer": {"type": "NFC"}` (verified 2026-10-15 for `Qwen/Qwen3-0.6B@c1899de2`,
`Qwen/Qwen2.5-0.5B-Instruct@main` and `unsloth/Qwen3.5-0.8B@23c69c53`), while `llama-bpe`
declares `"normalizer": null` (verified for `unsloth/Llama-3.2-1B-Instruct@5a8abab4` and the
family's other revisions), and llama.cpp applies none either. The normalizer belongs to the
tokenizer, not to a request shape, so the CLI, the chat path, the server and the DRY breaker
tails all get it. For a normalizing family the input is borrowed when it is already NFC; for the
others it is never touched.

The data is **generated and committed**, not a dependency. `scripts/gen_unicode_nfc.py` reads
CPython's bundled `unicodedata` (Unicode 15.0.0) and writes `src/tokenizer/nfc/tables.rs`
(canonical decomposition, combining class, composition and its second elements) plus the
differential corpus `tests/fixtures/tokenizer/nfc_vectors.json` (5 103 inputs in 8 named
sections, each answered by CPython). `src/tokenizer/nfc.rs` is the algorithm: canonical
decomposition (recursive, Hangul arithmetic), canonical ordering of each mark run, and canonical
composition with its blocked rule. NFC is **not** NFKC: compatibility forms (`U+FB01`, fullwidth)
are left alone. The generated constant and the fixture's `unicode_version` are asserted to be the
same data version, so an upgrade is a reviewable generator re-run.

**Divergence, deliberate and now one-directional.** For a `qwen2`/`qwen35` model llama.cpp
applies no normalizer, so on non-NFC input the two engines return different ids: minfer follows
the model's own `tokenizer.json`. For a `llama-bpe` model neither engine applies one, so they
agree; the corpus for that family carries decomposed entries whose reference ids are the
decomposed ones. DRY-breaker *matching* stays byte-exact (a non-NFC breaker matches nothing and is
refused by name), while the tails are tokenized like any other text, normalized only when the
rule declares it.

Measured on the cached GGUFs (dgxspark, 2026-10-15): the five Qwen-family models have
`encode("café")` == `encode("cafe\u{0301}")` — `[924, 58858]` for Qwen2.5/Qwen3 and
`[895, 56868]` for Qwen3.5 — while `llama-3.2-1b-instruct` keeps them apart:
`[936, 59958]` composed, `[936, 1897, 54939]` decomposed, which is what both references
return.

### 3.7 The BPE merge loop is compiled and heap-driven (#1092)

The merge table is no longer a `HashMap<(String, String), usize>` scanned once per
adjacent pair per round. `Tokenizer::merges` is a `BpeMerges`: each merge operand
and result is interned once, rules are keyed by the two `u32` symbol ids, and a
character that appears in no rule is left as a literal boundary (no merge can
cross it). The replay keeps a doubly-linked symbol list and a min-heap of
`(rank, left, right)` candidates; stale entries are discarded lazily. Lowest rank
wins, a tie goes to the leftmost occurrence, and the whole piece is O(L log L)
instead of the old scan-and-splice O(L²). The byte-level (`qwen2`, `llama-bpe`, …)
and raw-UTF-8 (`gemma4`) paths share that loop; `ignore_merges`, the pre-tokenizer
boundaries, and both byte fallbacks are unchanged.

The cost fixtures are committed under `tests/fixtures/tokenizer/cost/`: the two
2,000-character Chinese texts (`zh-unpunctuated-2000.txt` is one pre-tokenizer
piece, 931 reference ids; `zh-punctuated-2000.txt` is the same text with `，`
every 9 characters), `manifest.json` with every SHA-256, and `reference_ids.json`
from transformers 5.17.0 / tokenizers 0.23.3 on the model family's own
`tokenizer.json` (sha256 `c0382117…`). The ignored test
`tokenizer::tests::cost_fixtures_match_the_reference_and_the_1092_bars` asserts
every reference id and the four acceptance bars; run it in release on the
measurement box:

```text
cargo test --release -p minfer --lib cost_fixtures_match_the_reference_and_the_1092_bars -- --ignored --nocapture
```

Measured on DGX Spark GB10 (`aarch64`), the pinned `rustc 1.97.1`, release,
Qwen2.5-0.5B-Instruct q4_k_m (`sha256 74a4da8c…`), median of five, ids asserted on
every run. The "before" column is the fixture workspace's pre-change record on this
box (minfer `70305ac`, same toolchain; the merge loop is byte-identical between
that commit and the branch); "after" is this change:

| fixture | before (#1092 baseline) | after |
|---|---:|---:|
| `"a" * 8192` | 1,172.1 ms | 1.39 ms |
| `"a" * 16384` | 4,692.8 ms | 2.85 ms |
| ratio 16384/8192 | 4.00× | 2.04× |
| `zh-unpunctuated-2000` | 642.3 ms | 0.68 ms |
| `zh-punctuated-2000` (control) | 3.83 ms | 0.60 ms |

The unpunctuated text is the committed fixture (931 ids); the issue's earlier
498.5 ms row used a different 2,000-character text. This is a request-path cost
before prefill: `minfer bench` and `scripts/bench_matrix.py` pass token ids and
never call `encode`, so the pp/tg (prefill/decode) comparison is unaffected. The
book's Chapter 11 quote of the old loop is tracked in
[yusiwen/llm-inference-book#13](https://github.com/yusiwen/llm-inference-book/issues/13).

## 4. Gates

| Gate | Where | Reference |
|---|---|---|
| Template byte-for-byte rendering, per model | `src/template.rs` unit test over `tests/fixtures/chat/*.json` | transformers 5.17.0 `apply_chat_template` |
| The fixture template is the model's own | `#[ignore]`d real-model test: GGUF `tokenizer.chat_template` == fixture template and rendering matches | the cached GGUF |
| Loud refusal | unit test: an unsupported method/syntax fails and the error **names** the construct; a mutation of the callback (dropping a method) must make a previously-passing case fail | — |
| Template provenance | unit test: the file wins over the GGUF; an unreadable, empty or unrenderable file is a refusal **naming the file**; the two flags are refused together | the resolver's contract (ADR-0057) |
| `strftime_now` | unit test with a fixed clock: two renders are byte-identical, an unknown directive is refused by name, and a ticking clock forces `prefix_matched = false` | CPython `strftime` over the documented subset |
| `str`-method coverage | unit test: the fixture's method set **equals** `SUPPORTED_STR_METHODS`; `python3 scripts/gen_chat_fixtures.py --check` regenerates it | CPython 3.12.3 |
| The toy model itself | `python3 scripts/gen_toy_gguf.py --check` reproduces `tests/fixtures/toy/toy-qwen2-f32.gguf` byte for byte (113 KB, 1 layer, 260-token vocabulary); the five startup/template e2e run against it in CI, no cached model | the generator (#609) |
| Override path, byte for byte | unit test: each model fixture's template is written to a file, loaded through `load_template_file`, and rendered against the same transformers reference (5 × 7 cases, 35 checked) — a stray newline fails it | transformers 5.17.0 (`tests/fixtures/chat/*.json`) |
| Tools, byte for byte | unit test over `tests/fixtures/chat/tools_qwen2.5-0.5b-instruct.json`: five cases (one tool; two nested schemas carrying `<`, `&`, non-ASCII and a fractional default; no system message; a replayed tool response; a replayed tool round-trip) render byte-identically, and the fixture's template is the same text as the tools-free reference's | transformers 5.17.0 `render_jinja_template` (the function `apply_chat_template` calls), `scripts/gen_tools_fixture.py` |
| A message's own JSON | unit test: the replayed round-trip (user → assistant with `tool_calls` and null content → tool → generation prompt) renders byte for byte; the client's key order survives in both directions; a vendor key survives `| tojson`; the `(role, content)` adapter and the raw objects render identical bytes | transformers 5.17.0, `scripts/gen_tools_fixture.py` (#613) |
| A replayed call that reaches nothing refuses | unit + e2e: a template without a `tool_calls` branch and the ChatML fallback each refuse with kind `tool calls not rendered`; a vendor key does not trigger the check; a valid replay is served | the mechanical two-pass check (ADR-0062) |
| The request message surface | unit: a non-object message, a non-string `role`/`content`, a non-array or empty `tool_calls`, and a missing `id`/`function`/`name` or object `arguments` are `400`s naming `messages[i].tool_calls[j]` | OpenAI's shapes (#613) |
| A tool call is extracted | unit tests over `tests/fixtures/chat/parse_qwen2.5.json` (12 completions: one/two calls, content around them, string arguments, HTML/unicode, a `</tool_call>` inside a string, extra keys, prose, three truncated shapes), `parse_mistral_nemo.json` (7: one/two array calls, content before the call, an extra `id`, string arguments, a truncated array, prose), `parse_ministral3.json` (6: one/two name-in-anchor calls, content before the call, string arguments, a truncated arguments value, prose), `parse_llama31.json` (8: one/two calls with newline/`;` separators, content before the call, the `type` key, a truncated object, a completion without the tag, prose), `parse_qwen35.json` (7: one/two XML calls, content before the call, two parameters, HTML/unicode, a truncated parameter, prose) and `parse_gemma4.json` (7: one/two lenient-JSON calls, content before the call, a number, a nested object, a truncated body, prose), each compared to the reference's `tool_calls`; for object arguments the JSON rows assert the block's own bytes, while the XML and Gemma rows assert the serialized values | transformers 5.17.0 `chat_parsing.parse_response`: the released Qwen, Qwen3.5 and Gemma 4 templates for those fixtures, an authored `response_template` plus llama.cpp's parser as the second oracle for Mistral/Ministral/Llama, `scripts/gen_tool_call_parse_fixture.py` (#614), `scripts/gen_tool_call_family_fixtures.py` (#699/#708/#709/#710) |
| The deltas rebuild the call | unit test: the event→chunk mapping folded at six chunk splits equals the non-streaming `build_response`, for the Qwen block and each family fixture's call cases (character splits, so the XML row's non-ASCII value is covered; the name-in-anchor and lenient-JSON rows are included) | the shipped mapping (`types::chunks_for_tool_event`) |
| A truncated call refuses | unit + e2e: a block cut inside its JSON, or inside a partial closing tag, is an error; the HTTP surface answers `400` naming the block. The Qwen3.5 row refuses a truncated `<parameter>` (a recorded divergence from the reference's `{}`), and the Ministral 3 and Gemma 4 rows refuse a truncated arguments/body value | the parser (ADR-0063/ADR-0067/ADR-0068/ADR-0069) |
| `tool_choice` is constrained | unit: the JSON rows' grammar is the row's literals around each selected tool's `parameters` schema, compiled over a byte vocabulary; a closed `city` schema accepts the valid witness and refuses an extra key, and an uncompilable schema is an error, for the Qwen, Mistral Nemo, Ministral 3 and Llama 3.1 rows (the Ministral 3 grammar ends at the arguments). Qwen3.5's XML grammar fixes the wrapper and name and emits flat scalar `<parameter=…>` entries from the schema; its witness is accepted, an extra parameter is refused, and a nested-object schema is an error. Gemma 4's dialect grammar fixes the wrapper/name and emits the schema's objects, arrays and scalars in the lenient syntax; a dialect witness is accepted, an extra key is refused, a nested object/array is accepted, and a `pattern` is an error. e2e: `"required"` and a forced function return a `tool_calls` completion on the toy model (Qwen), each family's forced block is parsed over HTTP, `tool_choice: "required"` returns a call whose arguments carry only the schema's `city` for the Qwen, Mistral Nemo, Ministral 3, Llama 3.1, Qwen3.5 and Gemma 4 rows (seed 0; `maxLength`/`enum` keep the toy model bounded), and an unsupported schema and a `grammar` conflict are `400`s | the GBNF on the model's call format and the tool schema (#614/#699/#709/#710/#713/#715/#718, ADR-0066/ADR-0067/ADR-0068/ADR-0069/ADR-0070/ADR-0071/ADR-0073) |
| `tojson` is CPython's | unit test over `tests/fixtures/chat/tojson_cpython.json`: nine entries (separators, key order, `ensure_ascii=False`, unescaped HTML characters, controls, empty containers, non-object roots, the pretty form) compare byte for byte; an unhonoured keyword (`sort_keys`) is refused by name | CPython 3.12.3 `json.dumps`, `scripts/gen_chat_fixtures.py --check` |
| Key order survives the parse | unit test: the ordered carrier keeps `{"z":1,"a":…}` in document order through deserialize + re-serialize, and a tools request keeps `type` before `function` | the client's own JSON (#597) |
| Tools that reach nothing refuse | unit test: a template with no `tools` branch and the ChatML fallback each refuse with kind `tools not rendered` and name the cause; the same conversation without tools still renders | the mechanical two-pass check (ADR-0058) |
| The tools request surface | unit test: an empty array, a non-object entry, a non-`function` type, a missing `function`/`name`, `tool_choice` without `tools`, and the `auto`/`none`/`required`/forced-function arms | OpenAI's shapes, this engine's limits (#597) |
| Tools over HTTP | e2e on the toy GGUF with a template file: tools are a **400 naming the missing branch** while the same request without them is a 200; a template with a branch serves them; `tool_choice: "required"` is a 400 from the handler | the running server (#597) |
| The notice is a returned value | unit test: `startup_template` reports `announce_chatml` with the text it describes, for none/embedded/override/refused | the pairing contract (#602) |
| `serve` with an override | e2e: `serve --chat-template <good file>` prints its listening banner and `/health` answers `{"status":"ok"}` | the running server, against the toy GGUF |
| The override drives a request | e2e: a marker template that only refuses a one-message request answers **400 + its own text** on `/v1/chat/completions` and `/viz/run`, while the same request without the override answers 200 | the running server, against the toy GGUF (#607) |
| The notice prints once, before the banner | e2e on the toy GGUF (which carries no `tokenizer.chat_template`): `serve` and `viz` each print it exactly once, on an earlier line than their banner; `--cnv -st` prints it once with stdin closed (the turn comes from the positional prompt) | the running server, against the toy GGUF (#607) |
| Pre-tokenization split | `src/tokenizer.rs` unit test over `tests/fixtures/tokenizer/split_*.json` (4 values, 52-54 entries each) | the `tokenizer.json` regex evaluated by CPython `regex` |
| Token-id equality | `#[ignore]`d real-model test over `tests/fixtures/tokenizer/ids_*.json` (14 cached models, eight engines; the carbon-3b fixture carries 54 shared entries **plus 8 DNA entries**, because the shared corpus would never exercise the `<dna>` rule) | transformers `AutoTokenizer.encode` (Qwen2.5/Qwen3) or llama.cpp `llama-tokenize` on the same GGUF (Qwen3.5, `llama-bpe`, `lfm2`, and the SentencePiece model — for SPM the HF file is a *BPE* rendering of the vocabulary, so llama.cpp is the only reference for this engine, ADR-0045); the two agree on all 52 corpus entries where both exist (measured for `llama-bpe` too, 2026-10-15: llama.cpp and HuggingFace `tokenizers` agree 52/52) |
| Engine dispatch | `src/tokenizer.rs` unit test `the_tokenizer_model_is_a_dispatch` (ten accepted values — `none`/`no_vocab` and `whitespace` included, a **missing** key refused, an unknown value refused by name) | `tokenizer.ggml.model` in the artifact |
| SentencePiece session | `src/tokenizer.rs` unit tests `spm_merges_by_score_and_falls_back_to_byte_tokens` and `spm_prefixes_the_first_segment_with_a_space` (synthetic vocabulary: the scored chain, the `▁` prefix on/off, a byte fallback, the post-special re-prefix) | llama.cpp `llm_tokenizer_spm_session` (`llama-vocab.cpp:114`) |
| WordPiece session | `src/tokenizer.rs` unit tests `wpm_segments_by_longest_match_and_unknowns_whole_words`, `wpm_normalizer_options_follow_the_file`, `wpm_decode_unescapes_the_phantom_space_and_keeps_specials` (synthetic vocabulary: the phantom space, per-word `<unk>`, punctuation words, lowercase on/off, `strip_accents` on/off) | BERT's BasicTokenizer + WordPiece (`llama-vocab.cpp:777`/`:827`), whose definition is HuggingFace's `tokenizers` (ADR-0046) |
| NFD decomposition | `src/tokenizer/nfc/tests.rs` unit test `nfd_matches_cpython_on_the_committed_corpus` over the same 5 103 vectors, now carrying an `nfd` expectation | CPython `unicodedata.normalize('NFD', input)` |
| Unigram session | `src/tokenizer.rs` unit tests `ugm_picks_the_highest_scoring_segmentation`, `ugm_applies_the_charsmap_prefix_replacement` (a hand-built one-mapping XCDA table) and `ugm_whitespace_normalization_follows_the_file` | the model's own SentencePiece model (`sentencepiece` package), and llama.cpp's `llm_tokenizer_ugm_session` (`llama-vocab.cpp:963`) |
| gemma4 session | `src/tokenizer.rs` unit tests `gemma4_splits_on_newlines_and_does_not_byte_encode` and `gemma4_falls_back_to_byte_tokens` (a synthetic vocabulary whose `▁a` entry is reachable only without the byte-to-unicode step, and a `\n\n` entry that exists only whole) | the model's own `tokenizer.json` (BPE + `byte_fallback` + the `▁` `Replace`) and llama.cpp's gemma4 path (`llama-vocab.cpp:529`/`:630`) |
| rwkv session | `src/tokenizer.rs` unit tests `rwkv_takes_the_longest_match_and_unescapes_the_vocabulary` and `rwkv_emits_one_unknown_per_unmatched_byte` (a synthetic vocabulary whose `\x41` entry must decode to the byte `A` before it can match) | the model author's own tokenizer (`hf_rwkv_tokenizer.py` + `rwkv_vocab_v20230424.txt`) and llama.cpp's RVKV path (`llama-vocab.cpp:1247`/`:1285`) |
| hybriddna session | `src/tokenizer.rs` unit tests `hybriddna_cuts_a_block_into_marked_kmers_and_pads_the_tail` and `hybriddna_wraps_the_block_in_its_tags_and_stops_at_eof` | llama.cpp's own hybriddna engine on the artifact (`llama-vocab.cpp:1640`) — Carbon-3B's `tokenizer.py` documents the same rule but is not runnable here |
| plamo2 session | `src/tokenizer.rs` unit tests `plamo2_maximizes_the_declared_scores_not_the_match_length` (a case where splitting beats the longer piece, and the strict-`<` tie) and `plamo2_falls_back_to_byte_tokens_and_strips_a_leading_bom` | llama.cpp's own plamo2 engine on the artifact (`llama-vocab.cpp:1360-1592`) — the engine *is* the reference — with ADR-0050's probe as the cross-check |
| NFC normalization | `src/tokenizer/nfc.rs` unit tests over `tests/fixtures/tokenizer/nfc_vectors.json` (5 103 inputs: every decomposition, every composition pair, all 784 ordered mark pairs both after a starter and alone, Hangul, compatibility forms, a seeded random corpus), plus the per-rule table (`the_normalizer_follows_the_pre_tokenizer_rule`), the two synthetic-tokenizer arms, and the real-model gate (a normalizing family: `café == cafe\u{0301}`; `llama-bpe`: the decomposed corpus entries) | CPython `unicodedata.normalize('NFC', …)` for the tables; each family's `tokenizer.json` normalizer field for the declaration |
| Grammar (F2) + pinned sampler (F3) | existing suites | unchanged |

Each new gate is mutation-checked (break the implementation, watch the gate
fail, revert) and the mutation result is recorded in the PR.

## Decisions governing this document

This page is the *current contract*; the decisions behind it are frozen in the ADR corpus:
- [ADR-0019](adr/0019-a-chat-template-that-cannot-render-refuses-the-load.md) — A chat template that cannot be rendered refuses the load
- [ADR-0057](adr/0057-a-template-file-overrides-the-gguf-and-time-enters-through-one-clock.md) — A template file overrides the GGUF copy, and time enters a render through one injected clock
- [ADR-0058](adr/0058-tools-reach-the-prompt-as-the-client-wrote-them.md) — A request's tools reach the prompt as the client wrote them, and a template that drops them refuses by name
- [ADR-0062](adr/0062-a-request-message-reaches-the-prompt-as-the-client-wrote-it.md) — A request message reaches the prompt as the client wrote it, and a replayed tool call that reaches nothing refuses by name
- [ADR-0063](adr/0063-a-completion-s-tool-call-is-extracted-and-tool-choice-constrains-the-model-s-own-format.md) — A completion's tool call is extracted, and `tool_choice` is a grammar on the model's own call format
- [ADR-0066](adr/0066-a-tool-call-format-is-a-table-row.md) — A tool-call format is a table row
- [ADR-0067](adr/0067-qwen3-5-xml-call-is-parsed-and-its-arguments-are-serialized-json.md) — Qwen3.5's XML call is parsed, and its arguments are serialized JSON
- [ADR-0068](adr/0068-ministral-3-puts-the-name-in-the-anchor.md) — Ministral 3 puts the name in the anchor, and the grammar ends at the arguments
- [ADR-0069](adr/0069-gemma-4-s-call-is-a-lenient-json-body.md) — Gemma 4's call is a lenient JSON body, and its arguments are serialized
- [ADR-0070](adr/0070-tool-choice-constrains-the-arguments-to-the-offered-tool-schema.md) — `tool_choice` constrains the arguments to the offered tool's schema
- [ADR-0071](adr/0071-qwen3-5-s-xml-call-gets-its-own-tool-choice-grammar.md) — Qwen3.5's XML call gets its own `tool_choice` grammar
- [ADR-0073](adr/0073-gemma-4-s-lenient-body-gets-a-dialect-tool-choice-grammar.md) — Gemma 4's lenient body gets a dialect `tool_choice` grammar
- [ADR-0042](adr/0042-the-tokenizer-applies-the-models-declared-nfc-normalizer.md) — The tokenizer applies the model's declared NFC normalizer
- [ADR-0043](adr/0043-a-special-token-is-declared-by-the-file-never-inferred-from-its-name.md) — A special token is declared by the file, never inferred from its name
- [ADR-0044](adr/0044-the-input-normalizer-follows-the-pre-tokenizer-family.md) — The input normalizer follows the pre-tokenizer family's declaration
- [ADR-0045](adr/0045-the-tokenizer-engine-is-a-dispatch-on-tokenizer-ggml-model.md) — The tokenizer engine is a dispatch on `tokenizer.ggml.model`
- [ADR-0046](adr/0046-wordpiece-is-the-third-engine-and-follows-berts-normalizer.md) — WordPiece is the third engine, and it follows BERT's normalizer
- [ADR-0047](adr/0047-the-unigram-engine-reads-the-files-charsmap-and-sentencepiece-is-its-reference.md) — The unigram engine reads the file's charsmap, and SentencePiece is its reference
- [ADR-0048](adr/0048-gemma4-is-a-bpe-over-raw-utf8-and-its-rule-comes-from-the-model-value.md) — gemma4 is a BPE over raw UTF-8, and its rule comes from the model value
- [ADR-0049](adr/0049-rwkv-is-a-trie-over-decoded-bytes-and-its-unknown-role-is-conditional.md) — rwkv is a trie over decoded bytes, and its unknown role is conditional
- [ADR-0050](adr/0050-plamo2-is-a-backward-dp-over-the-files-own-scores-and-the-automaton-is-an-index.md) — plamo2 is a backward DP over the file's own scores, and llama.cpp's automaton is an index
- [ADR-0051](adr/0051-hybriddna-is-the-gpt2-engine-plus-a-dna-kmer-block.md) — hybriddna is the gpt2 engine plus a DNA k-mer block
- [ADR-0052](adr/0052-none-is-a-vocabulary-less-file-and-the-checked-entry-points-are-how-it-refuses.md) — none is a vocabulary-less file, and the checked entry points are how it refuses
- [ADR-0053](adr/0053-whitespace-is-the-gpt2-engine-behind-a-whitespace-cut-and-has-no-artifact-gate.md) — whitespace is the gpt2 engine behind a whitespace cut, and it has no artifact gate
- [ADR-0054](adr/0054-jina-v1-en-is-the-plain-gpt2-pre-rule.md) — jina-v1-en is the plain GPT-2 pre rule, not a Qwen variant
- [ADR-0055](adr/0055-ignore-merges-is-a-whole-piece-shortcut-and-the-llama3-group-sets-it.md) — ignore_merges is a whole-piece shortcut, and the llama3 pre group sets it
- [ADR-0056](adr/0056-a-missing-byte-token-is-accepted-only-when-no-token-can-reach-it.md) — a missing byte token is accepted only when no token can reach it
