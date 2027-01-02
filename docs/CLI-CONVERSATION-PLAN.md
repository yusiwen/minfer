# CLI multi-turn conversation plan

**Status:** Design Document + implementation record
**Date:** 2026-08-22
**Reference code:** llama.cpp `tools/cli/cli-context.cpp` (the current client-server CLI), legacy `examples/main/main.cpp` (the standalone interactive loop, before commit `1d36b3670`), `common/chat.h` / `common/chat.cpp` (the template mechanism)

> **Revision 1 (2026-08-22) — Phase 0 implemented.** `template::format_single` + `FormattedDelta`
> landed (§5.3), six unit tests green: delta correctness (assistant content is not fed back) and
> the trailing-newline compensation (both asserted in one test), no compensation when there is no
> newline, an empty prefix, the prefix-failure fallback (reverse template), the template-less
> ChatML fallback, and null-content history. The token-level equality assertion was deferred to the
> L1.5 KV equivalence test, which needs a real tokenizer and model (§8.4).
>
> **Revision 2 (2026-08-22) — Phase 1 implemented.** `src/conversation.rs` landed: the `Engine` /
> `TokenCodec` abstractions + `GraphEngine` (a model reference, a session-private `GraphCache` and
> `n_ctx`) + `Conversation` (pure logic state) + `start`/`user_turn`/`regen_turn`/`clear` + EOG/EOT
> handling. 13 mock unit tests green + 1 `#[ignore]` real-model two-turn smoke
> (`conversation_real_model_smoke`). Design refinements found and made while implementing, against
> §5 as first written:
> 1. **Cache ownership**: `Conversation` does **not** hold the `GraphCache` — the cache belongs to
>    `GraphEngine`. That avoids the `&mut self` / `&mut cache` borrow conflict and lets the Engine be
>    replaced by a mock (§5.2's data structure was revised accordingly).
> 2. **EOG goes into the KV**: the EOG token the model stops on must be decoded into the KV (canonical
>    rendering carries an EOG marker after an assistant message), and llama.cpp also decodes the EOG
>    before stopping — otherwise the §5.4 invariant breaks.
> 3. **Stop-string tokens do not enter the KV** (llama.cpp keeps them): a stop string is not part of
>    the canonical text, so it enters neither `stream_tokens` nor the sampling window, and the
>    invariant holds strictly.
> 4. **The penalty window is refilled after the delta is appended** (llama.cpp feeds the prompt tokens
>    into the sampler window; same semantics).
> 5. `Engine` gains `reset_cache()` (used by a full reload and by `/clear`).
>
> **Revision 3 (2026-08-22) — Phase 2 implemented.** CLI wiring (`crates/minfer-cli/src/main.rs`):
> `--cnv`/`-st`/`--system`/`-mli`/`--color [on|off|auto]`; `--cnv` together with `--no-template` is a
> loud error before the model load; the slash commands `/exit` `/quit` `/clear` `/regen` `/help`; the
> `> ` prompt plus the flush discipline; every turn reports `[turn N] prefill X tokens, generated Y
> tokens` on stderr (the incrementality assertion reads it). README gained the session usage. Tests:
> three fast process-level tests (argument validation, run by default) + four `#[ignore]` real-model
> conversation tests (`tests/conversation_cli.rs`, a scripted session over a stdin pipe; ~10 minutes
> on a scalar CPU). Decision point 3 landed as: **the MVP does not implement Ctrl+C interruption**
> (EOF exits; Ctrl+C takes the default termination), and the signal semantics were left for later —
> they landed in Revision 6 ([#800](https://github.com/yusiwen/minfer/issues/800)).
>
> **Revision 4 (2026-08-22) — Phase 3 implemented.** Overflow truncation + reload (§5.7) and
> `--session` persistence (§5.8) landed:
> - `user_turn`'s overflow path: drop the oldest non-system turn (`drop_oldest_turns_until_fits`, a
>   user+assistant pair) → full reload → continue the turn; `TurnOutcome.dropped_turns` reports it
>   (the CLI prints a `<<context full: dropped oldest N turn(s)>>` warning). A single message that is
>   too long still reports `ConvError::ContextFull` (state rolled back: the user message is popped and
>   the EOT flag reset).
> - `--session <FILE>`: `messages_to_json`/`messages_from_json` (OpenAI-style
>   `[{"role","content"}]`, structurally identical to the server's ChatMessage) + `load_history` (a
>   full reload after loading; the KV state is not serialized), written on exit.
> - Tests: +4 unit tests (overflow truncation / single message too long / session JSON round trip /
>   load_history reload); +2 `#[ignore]` real-model process tests (continue after overflow, session
>   save → load → continue round trip). The full suite: 142 passed.
>
> **Revision 5 (2026-09-16) — the overflow path became KV context shifting (C2).** §5.7's "future
> work" has landed: when `Conversation::user_turn` overflows it first deletes the dropped turn's KV
> row range with `Engine::kv_rm` (leaving the system range alone), then prefills only this turn's
> delta; the token boundary is derived from the chat template and **verified segment by segment
> against the KV stream**, and anything that cannot be verified falls back to truncate-and-reload
> (exact). Two existing defects were fixed on the way: the first turn never prefilled `--system` (so
> the system prompt never entered the KV), and a pending EOT write with a full context panicked out
> of bounds. See `ARCHITECTURE-EXECUTION-PLAN.md` §5, the C2 record.
>
> **Revision 6 (2026-11-10) — Ctrl+C interruption landed ([#800](https://github.com/yusiwen/minfer/issues/800)).**
> Decision point 3 is closed: `TurnParams.cancel` carries a `CancelToken`, both generation loops
> (normal and speculative) check it once per token (per round), and a cancellation is reported as
> `TurnOutcome.cancelled`, **not** as `hit_n_predict`. The semantics follow llama.cpp: the first
> Ctrl-C during generation interrupts the turn (the partial answer stays in the history,
> `need_insert_eot` is set, and the next turn writes the EOT first), a second Ctrl-C or one while
> idle exits 130. The REPL issues a fresh token per turn (the `CancelToken` is not reset). Tests: +5
> unit tests (`src/conversation/tests/cancel.rs`: a normal turn, the next turn can continue, a
> pre-cancelled token, `complete_tokens`, a speculative round); mutation: removing either check makes
> its test run to `n_predict` and go red.

---

## Contents

1. [Overview](#1-overview)
2. [Goals and scope](#2-goals-and-scope)
3. [How llama.cpp does it](#3-how-llamacpp-does-it)
4. [Where minfer stands](#4-where-minfer-stands)
5. [Target design](#5-target-design)
6. [Comparison with llama.cpp](#6-comparison-with-llamacpp)
7. [Phased plan](#7-phased-plan)
8. [Test strategy](#8-test-strategy)
9. [Open questions and decision points](#9-open-questions-and-decision-points)

---

## 1. Overview

minfer's CLI (`crates/minfer-cli/src/main.rs`) is **single-shot** today: one prompt → render one user
message → prefill → decode → exit. The server path (`crates/minfer-cli/src/server/`) already
supports multi-message rendering and the full decode loop, but the CLI cannot hold a conversation.

This document designs conversation mode for the minfer CLI, using two generations of the llama.cpp CLI
as references. The core strategy is **append-only KV + incremental template rendering** (the legacy
llama.cpp route): the whole conversation accumulates in the KV cache, and each turn prefills and
decodes only the new message. The current llama.cpp CLI instead re-sends the entire history every
turn.

---

## 2. Goals and scope

### Goals

- `minfer <model> --cnv` enters conversation mode: a `> ` prompt loop that waits for the next input
  after the model answers
- Each turn computes only the increment (O(tokens added by the turn)), so a long session does not
  degrade
- The multi-turn history is rendered through the chat template correctly (reusing
  `template::render_messages`)
- Everything the current sampler, stop handling and UTF-8-safe output already do carries over
  (identical to the server)

### Scope (MVP)

| Item | Description |
|---|---|
| Conversation loop | `--cnv`, including a first message (`--cnv "first message"`) |
| Incremental template rendering | `template::format_single` (the diff method, matching `common_chat_format_single`) |
| EOG / EOT handling | model self-stop, plus an EOT when EOG was not reached, keeping the KV equal to the template's canonical output |
| Commands | `/exit` `/clear` `/regen` `/help` |
| Context overflow | truncate the history + full reload (MVP); KV shifting listed as follow-up |
| Single-turn mode | `-st/--single-turn` (for scripts and tests) |
| `--system` system prompt | new in conversation mode |

### Non-goals (MVP)

- KV context shifting (llama.cpp's `seq_rm`/`seq_add`) — outside the MVP; it landed later as C2
  (§5.7, Revision 5)
- Session persistence `--session` (llama.cpp serializes the KV state; minfer stores the messages
  only) — outside the MVP; it landed in Phase 3 (§5.8, Revision 4)
- Raw interactive mode (`--in-prefix`/`--in-suffix`/`-r` reverse-prompt without a template) — an
  optional Phase 4
- Multi-line paste UI, `/read` `/glob` file injection, finer coloured UI

---

## 3. How llama.cpp does it

llama.cpp has two generations of CLI with different trade-offs:

### 3.1 The two generations

| | Legacy `examples/main/main.cpp` (standalone process) | Current `tools/cli/cli-context.cpp` (client-server) |
|---|---|---|
| Conversation state | `chat_msgs: vector<common_chat_msg>` in memory; the KV cache accumulates the whole conversation | a `messages: json` array; every turn sends the **entire history** to the server |
| Work per turn | O(added delta): incremental template rendering + prefill/decode only the new tokens | O(whole history): the server prefills again per request (with its own prompt-cache optimization) |
| Template | `common_chat_format_single` (**the diff method**, see §3.2) | the full `common_chat_templates_apply` |
| Turn termination | EOG token / reverse-prompt (`-r`) | EOG / stop strings |
| Interruption | first Ctrl+C interrupts generation (`need_insert_eot`), second exits | Ctrl+C stops generation / exits |
| Session persistence | `--prompt-cache`: the token stream plus the KV state on disk; a prefix match on load skips the recompute | none |
| Context overflow | KV context shift (`llama_kv_self_seq_rm/add`, keeping `n_keep`) | server slot handling |
| Commands | no slash commands (Ctrl+C / EOF) | `/exit` `/regen` `/clear` `/read` `/glob` `/image` |
| Startup | `-cnv` turns on automatically when a template exists; `-st` is single-turn | `--single-turn` |

### 3.2 Incremental rendering (the diff method) — the core trick

`common_chat_format_single(tmpls, past_msg, new_msg, add_ass)` (`common/chat.cpp:653`):

```
fmt_past = apply(messages = past_msg,        add_generation_prompt = false)
fmt_new  = apply(messages = past_msg + new,  add_generation_prompt = add_ass)
delta    = fmt_new[fmt_past.len() ..]        // assumes fmt_new starts with fmt_past
if add_ass && fmt_past ends with '\n': delta = "\n" + delta   // trailing-newline compensation
```

The points that matter:

- **A diff instead of the whole text**: what the assistant already generated sits in the `fmt_past`
  prefix, so the diff never feeds it back to the model. Each turn appends only "the new user
  message + the generation prompt" to the KV.
- **Trailing-newline compensation**: templates emit `\n` after every message. That newline belongs
  to the prefix's tail, so the diff eats it, but the canonical text needs it (after the EOG, before
  the next `<|im_start|>`), so the code adds it back by hand. The EOG the model generates (say
  `<|im_end|>`) does **not** carry that `\n` by itself.
- **The prefix assumption**: `fmt_new` must start with `fmt_past`. That always holds for a
  deterministic template (no `now`, no randomness).

### 3.3 The turn loop (the legacy main.cpp state machine)

```
init:  chat_add_and_format("system", -sys) + chat_add_and_format("user", -p)
       -> render it all -> prefill into the KV (positions 0..n)
decode: assistant_ss accumulates the generated text
        EOG token hit -> chat_add_and_format("assistant", assistant_ss) records it in the history
                       -> is_interacting = true -> LOG("\n> ") -> read input
input:  user_inp = chat_add_and_format("user", buffer)   // returns the delta
        if need_insert_eot: write the EOT token first    // only after a Ctrl+C interruption
        tokenize(delta), append to embd_inp -> continue from the existing KV
        clear assistant_ss
overflow: n_past + embd.size() >= n_ctx -> seq_rm + seq_add shift (keep n_keep, drop half)
```

The key detail (`need_insert_eot`, main.cpp:42/70/910): the flag is set when the user presses Ctrl+C
in the middle of generation. Before the next turn's input, the EOT (or EOS if the template has no
EOT) is written into the KV, so the history stays equal to the template's output.

### 3.4 What the current client-server CLI is worth borrowing

`cli-context.cpp`'s `messages` array and turn loop are simple. What is worth borrowing is the **UX
layer**:

- slash commands: `/exit`, `/regen` (delete the last assistant message and send again), `/clear`
  (empty it and replay the system message)
- `--single-turn`: the equivalent of `-st`
- Ctrl+C: interrupt during generation, exit when idle (the `cli.cpp` signal_handler)
- banner: a list of the commands (`/exit or Ctrl+C`, `/regen`, `/clear`, …)

> Note: the current llama.cpp CLI's `/regen` is simple only because it re-sends the whole history
> every turn and the server prefills again. With append-only KV, minfer's `/regen` needs a KV rollback
> (see §5.6) — that is exactly the difference between this design and the current llama.cpp CLI.

---

## 4. Where minfer stands

### 4.1 Today (`crates/minfer-cli/src/main.rs`)

```
read the prompt (argument or one line of stdin) -> get_chat_template(GGUF) -> render_template(one user message)
-> encode -> model.forward() prefill -> decode loop (penalties -> top-k -> top-p -> temp)
-> byte-level stop-string match -> print -> exit
```

The single-shot flow differs from a conversation only by "the loop + history + incremental
rendering"; the decode loop itself is reusable as it stands.

### 4.2 Reusable pieces (all implemented and tested)

| Component | Location | Use |
|---|---|---|
| `render_messages(template, messages, add_gen_prompt, bos)` | `src/template.rs` | multi-message rendering + the ChatML fallback (the server uses it) — the two rendering primitives of the diff method |
| `forward_cached(model, tokens, positions, n_out, n_ctx, &mut GraphCache)` | `src/models/qwen2/graph.rs:311` | position addressing, KV regions persisting across rebuilds, explicit n_ctx — **the basis of append-only KV** |
| `GraphCache::new()` | `src/graph/cache.rs` | one cache per session (the same usage as the server's `slot.rs`) |
| `sampler::{sample_with_penalties, recent_window, match_stop_suffix}` | `src/sampler.rs` | the sampling chain / the penalty window / stop-string suffix matching |
| `Tokenizer::{encode, decode_bytes, complete_utf8_prefix_len}` | `src/tokenizer.rs` | byte-level decoding, UTF-8-safe output |
| `is_stop_token` (eos / im_end) | `crates/minfer-cli/src/main.rs:511` | EOG detection |
| the server's decode-loop pattern | `src/server/chat.rs` | the reference implementation of penalties/stop/UTF-8 (rev-5 correction: stop matching runs over the **whole** byte stream) |

### 4.3 Gaps

1. **The CLI uses `forward()` (a process-global cache + max_seq_len)** — conversation mode must use
   `forward_cached(..., params.n_ctx, &mut conv.cache)`: it obeys `--n-ctx`, and the memory drops
   (an f32 KV for the full max_seq_len is ~3 GB on the 0.5B, while `n_ctx=4096` is ~0.4 GB).
2. **No `format_single` (diff rendering)** — `render_messages` is the full-render primitive; the
   incremental wrapper is missing.
3. **No conversation state / interactive loop / slash commands.**
4. **No EOT insertion, overflow handling, `/regen` rollback.**

---

## 5. Target design

### 5.1 Overall strategy: append-only KV + incremental rendering (the legacy llama.cpp route)

The reasons for the choice:

1. minfer's graph path keeps KV regions **addressed by position and persistent across graph
   rebuilds** (`forward_cached`), so appending works naturally and needs no graph change at all
   (legacy llama.cpp's free `n_past` is isomorphic to minfer's "positions are data").
2. Each turn computes only the increment: a long session costs O(turn delta) rather than O(the whole
   history) to re-prefill every turn.
3. minfer's CLI is a standalone single process (no server layer), the same architecture as legacy
   `main.cpp`, whereas the current llama.cpp CLI re-sends everything because it is a server client
   by design.

### 5.2 Data structures (new module `src/conversation.rs`)

```rust
/// One multi-turn conversation session (pure logic state; inference state lives in `Engine` —
/// rev 2: the cache belongs to `GraphEngine`, to avoid a borrow conflict and to allow a mock,
/// see Revision 2 note 1).
pub struct Conversation {
    /// Recorded messages (role, content). Structurally identical to the server's ChatMessage;
    /// a null content is supported.
    pub messages: Vec<(String, Option<String>)>,
    /// The complete token stream in the KV (prefill delta + generated + manually inserted EOT).
    /// Used for: seeding the penalty window, /regen rollback, consistency checks (debug).
    pub stream_tokens: Vec<u32>,
    /// The next write position (a strict invariant: == stream_tokens.len()).
    pub current_pos: usize,
    /// Where the current assistant turn started (/regen's rollback point = the position of this
    /// turn's first delta token).
    pub turn_pos: usize,
    pub rng: StdRng,
    /// The penalty window; each turn takes 64 from the tail of stream_tokens after the delta is
    /// appended (llama.cpp's repeat_last_n).
    pub prev_tokens: Vec<u32>,
    /// The EOG set (eos + im_end).
    pub eog: Vec<u32>,
    /// The template EOG (im_end, or eos if absent); inserted when a turn ends without EOG.
    pub eot_token: u32,
    /// The previous turn did not end with EOG -> write the EOT before the next turn's input.
    pub need_insert_eot: bool,
    /// tokenizer.chat_template; None -> ChatML fallback rendering.
    pub template: Option<String>,
    pub bos_text: String,
    pub n_ctx: usize,
}
```

### 5.3 Incremental rendering: `template::format_single`

New in `src/template.rs`, matching `common_chat_format_single` exactly:

```rust
pub fn format_single(
    template: &str,
    messages: &[(String, Option<String>)],   // the recorded history
    new_msg: (String, Option<String>),
    add_generation_prompt: bool,
    bos_token: &str,
) -> String {
    let fmt_past = if messages.is_empty() { String::new() } else {
        render_messages(template, messages, false, bos_token)
    };
    let mut all = messages.to_vec();
    all.push(new_msg);
    let fmt_new = render_messages(template, &all, add_generation_prompt, bos_token);
    let mut out = String::new();
    if add_generation_prompt && !fmt_past.is_empty() && fmt_past.ends_with('\n') {
        out.push('\n');                       // trailing-newline compensation (§3.2)
    }
    if fmt_new.starts_with(&fmt_past) {
        out.push_str(&fmt_new[fmt_past.len()..]);
    } else {
        // prefix failure (a non-deterministic template) -> return the whole text and flag it;
        // the caller falls back to a full reload
        out = fmt_new;
        // report prefix_mismatch through the return value or a Result
    }
    out
}
```

### 5.4 The KV consistency invariant (the basis of this design's correctness)

> **Invariant**: at any moment, what the KV holds at positions `0..current_pos` equals the token
> prefix of `tokenize(render(messages, add_generation_prompt = false))`.

How it is achieved:

1. Each turn's delta comes from the diff method (its tokenized content equals the canonical text's
   new part);
2. A turn that did not end with EOG writes the EOT before the next turn
   (`forward([eot], [current_pos])`), so the assistant message ends with the template's
   `<|im_end|>` in the KV;
3. Known deviation: BPE merges across a boundary can make
   `tokenize(fmt_past) + tokenize(delta) != tokenize(fmt_new)`, the same limitation llama.cpp has.
   In practice the equality holds for the ChatML / Llama3 templates: the tests assert it, and
   production tolerates a violation because the model is robust to a changed boundary token, as in
   llama.cpp;
4. Fallback: if `format_single` fails the prefix assumption or a `debug_assert` on consistency
   breaks → a full reload (reset the cache → render the whole history → prefill it all). Nothing is
   lost but one prefill's worth of time.

> The invariant also simplifies future features: overflow truncation (§5.7), `/regen` rollback and
> session replay (§5.8) all become "render the same message list again", and the token stream is
> guaranteed to line up with the KV.

### 5.5 The turn lifecycle

<figure class="book-figure">{{#include figures/44-turn-lifecycle.svg}}</figure>

*Figure 44.1 - one turn from the first prompt to the next `> `: init renders and prefills, then each turn writes a pending EOT, formats its delta, checks overflow, prefills only the delta, decodes, and branches on why generation ended.*

The decode loop keeps the skeleton of the existing `main.rs` loop; the changes are:

- `forward()` → `forward_cached(..., params.n_ctx, &mut conv.cache)`;
- the initial `positions` start at `current_pos` (not 0);
- `prev_tokens` is refilled every turn (`recent_window(stream_tokens, 64)`) and maintained during
  decoding as generation continues;
- the assistant text accumulates by bytes (`decode_bytes` + `incomplete_utf8`) and becomes a String
  in the history when the turn ends.

### 5.6 Commands and UX

| Command | Behaviour |
|---|---|
| `/exit` `/quit` | exit (same as EOF / Ctrl+D) |
| `/clear` | clear the history and the KV: empty `messages` (keeping the system message), a fresh `GraphCache`, `stream_tokens`/`current_pos` back to zero |
| `/regen` | regenerate the last assistant answer: pop the last assistant message → `current_pos = turn_pos` (a position-addressed region just rewinds the pointer, **no data moves at all** — the region's second half holds stale data that is never read again) → replay the turn from step 5 |
| `/help` | help |
| (Phase 3) `/save <file>` `/load <file>` | session persistence (§5.8) |

UX (aligned with llama.cpp):

- the `> ` prompt (an assistant turn ends by printing `\n> `);
- three colours: assistant output / user input / prompt, with `--color auto` (tty detection);
- Qwen3 `<think>…</think>` reasoning blocks highlighted in grey (`ThinkHighlighter`, streaming-safe
  because the marker can be split across tokens): grey on entry (`\x1b[90m`), and the assistant
  colour on exit (green in conversation mode; the default colour in normal mode, enabled on a tty
  or with `MINFER_COLOR=1`; no ANSI at all on a pipe);
- Ctrl+C: the first during generation → interrupt (`need_insert_eot = true`); while idle → exit
  (code 130);
- `-mli/--multiline-input`: multi-line input (the MVP may simply submit on a blank line; `\`
  continuation is a refinement).

> `/regen`'s rollback correctness rests on the §5.4 invariant: after the KV rewinds to `turn_pos`,
> replaying the same user delta writes the same token stream at the same positions as before (same
> content → the same KV regions at the same positions), so the model sees exactly what it saw before
> and only the sampling draws anew.

### 5.7 Context overflow

**MVP (recommended): truncate + full reload**

1. Keep the system message (if any); drop the oldest non-system turns from the head of `messages`
   until `rendered remaining history + the new delta` fits in n_ctx;
2. A fresh `GraphCache`, `stream_tokens` emptied, `current_pos = 0`;
3. `render_messages(remaining history, add_gen_prompt=false)` and prefill it all;
4. Continue the turn normally; print the warning `<<context full: dropped oldest N turns>>`.

Cost: one O(remaining history) prefill (seconds on the 0.5B at `n_ctx=4096`), acceptable for the MVP.

**Landed (2026-09-16, Phase C / C2): KV context shifting (llama.cpp's `seq_rm`/`seq_add`)**
In minfer a position is data and a KV region is a contiguous f32 array per layer. A shift is
therefore a `memmove` of each layer's region, plus redoing RoPE and adjusting `current_pos`, **with
no graph change** (`GraphAllocator::kv_rm(start, len, &rope)`; `start > 0` means "keep the system
message and drop a middle section", exactly this section's case). An overflowing turn no longer
reloads the retained history; it prefills only its own delta: 0.5B Q4_0 / `n_ctx=192` measured 185 →
14 tokens (≈13×).
The retained rows keep the values they were written with, so they still reflect the dropped context.
That is an inherent approximation, recorded as a named tolerance class in the C2 record in
`ARCHITECTURE-EXECUTION-PLAN.md` §5. `MINFER_NO_CONTEXT_SHIFT=1` restores the exact "truncate + full
reload" path, and an unverifiable boundary falls back to it automatically, printing the reason.

**Fallback**: still does not fit after truncation (a single message too long) → report an error and
exit.

### 5.8 Session persistence (optional Phase 3)

- `--session <file>`: `messages` written as JSON (`serde_json`, already a dependency; the format is
  compatible with the server's `ChatMessage`: `[{"role": ..., "content": ...}, ...]`);
- after loading, a **full reload** (no KV state is serialized: llama.cpp stores the token stream plus
  the KV state and restores in a second, while minfer's MVP does not. Thanks to the §5.4 invariant,
  the reloaded session is identical to the continued one, at the cost of one extra prefill);
- legacy llama.cpp's "load a session, match the token prefix and skip the recompute" is a future item.

### 5.9 CLI arguments (new)

```
--cnv, --conversation      enable multi-turn conversation (off by default; single-shot usage stays compatible)
-st,  --single-turn        exit after one turn (scripts / tests)
--system <STR>             the system prompt (conversation mode; defaults to the template's or ChatML's)
-mli, --multiline-input    multi-line input (submit on a blank line)
--color [on|off|auto]      output colour (auto by default = tty detection)
--session <FILE>           session save/load (Phase 3)
(optional Phase 4) -r/--reverse-prompt, --in-prefix, --in-suffix (raw interaction)
```

- `--cnv` and `--no-template` are mutually exclusive: conversation mode needs a template or the
  ChatML fallback; `--cnv --no-template` → an error (raw interactive mode is Phase 4).
- Default decision: llama.cpp turns conversation mode on automatically when a template exists
  (`COMMON_CONVERSATION_MODE_AUTO`). minfer **keeps an explicit `--cnv`**, so the README's
  `minfer <model> "hello"` single-shot contract is not broken. Auto remains an alternative decision
  point; see §9.
- While at it (an optional Phase 0 cleanup): switch the single-shot path to
  `forward_cached(..., params.n_ctx, ...)` as well, dropping the KV memory from `max_seq_len` to
  `n_ctx` (0.5B: ~3 GB → ~0.4 GB); logits are unchanged while the position stays below n_ctx, so it
  is safe.

---

## 6. Comparison with llama.cpp

| llama.cpp | minfer's design | Why it differs |
|---|---|---|
| `common_chat_format_single` diff rendering | `template::format_single` (§5.3) | line-for-line: two renders + a diff + the trailing `\n` compensation |
| `chat_add_and_format` + appending to `embd_inp` | `Conversation::stream_tokens` + appending through `forward_cached` | the same shape: the KV keeps accumulating |
| EOG → record the assistant history → `\n> ` read input | the same (§5.5) | — |
| `need_insert_eot` (Ctrl+C only) | **uniform**: any end without EOG sets it (§5.5-b) | stricter than llama.cpp, keeps the §5.4 invariant; the cost is one EOT decode |
| `common_sampler_reset` + feeding the prompt into the sampler | `prev_tokens = recent_window(stream_tokens, 64)` refilled per turn | the same effect, simpler |
| KV context shift (`seq_rm/add`) | region `memmove` + redoing RoPE (§5.7, C2) | the mechanism is exact (retained bytes unchanged), the result approximate (retained rows keep the old context), see the §5.7 note |
| `--prompt-cache` (token + KV state) | Phase 3: messages JSON only + a reload (§5.8) | KV serialization is a later item |
| the current CLI's `/exit /regen /clear` | the same, plus `/help` (§5.6) | `/regen` rewinds the KV pointer, see the §5.6 note |
| `-cnv` auto-enabled | `--cnv` enabled explicitly (§5.9) | backward compatibility |
| `-st/--single-turn` | `-st` | the same |

---

## 7. Phased plan

### Phase 0: template diff rendering (`src/template.rs`)

**Status: implemented (rev 1).** `format_single(template: Option<&str>, messages, new_msg,
add_generation_prompt, bos_token) -> FormattedDelta{text, prefix_matched}`; `template=None` takes the
ChatML fallback. Tests in §8.8 (six unit tests, `cargo test format_single`).

- Add `format_single` (§5.3): the diff + the trailing `\n` compensation + the prefix-failure report.
- (Optional cleanup) switch the single-shot path to `forward_cached(..., params.n_ctx, ...)`.
- Tests:
  - ChatML / Llama3-style templates: `format_single(past, ("user", x))` diffs correctly;
  - the compensation logic: past ending in `\n` vs not;
  - the prefix-failure fallback: a non-deterministic template returns the whole text plus the flag;
  - the token-level assertion: `tokenize(fmt_past) + tokenize(delta) == tokenize(fmt_new)` (for the
    standard templates) → **deferred to the L1.5 KV equivalence test**.

### Phase 1: the conversation core (new module `src/conversation.rs`)

**Status: implemented (rev 2).** `conversation::Engine`/`TokenCodec`/`GraphEngine`/`Conversation`
(`start`/`user_turn`/`regen_turn`/`clear`) + 13 mock unit tests + `#[ignore]` real-model smoke
(`cargo test --bin minfer conversation_real_model_smoke -- --ignored`, 0.5B, two turns, ~9 minutes on
a scalar CPU, faster on Metal). The design refinements are in Revision 2 (the cache belongs to
GraphEngine, EOG enters the KV, stop-string tokens do not, the penalty window is refilled after the
delta).

- The `Conversation` struct (§5.2, **the cache revised to belong to `GraphEngine`**) + the turn loop
  (§5.5).
- **The turn loop must be written against the `Engine` abstraction** (`trait Engine { fn forward(...);
  fn reset_cache(); }`, the real implementation wrapping `forward_graph_cached`) — that is the
  precondition for the L1 mock tests (§8.2).
- EOG / EOT handling, the uniform `need_insert_eot` insertion (the EOG is decoded into the KV;
  stop-string tokens are not).
- `prev_tokens` refilled after the delta is appended each turn; `stream_tokens` maintained
  throughout.
- Tests:
  - state-machine unit tests (a mock, no model): when the EOT is inserted, how `messages`
    accumulates, that `turn_pos` is recorded;
  - consistency unit tests: simulated token streams verifying the §5.4 invariant (a
    special-token-aware FakeCodec);
  - a real-model integration smoke: `#[ignore]`, Qwen2.5-0.5B, two turns (no U+FFFD, incrementality,
    positions in range).

### Phase 2: CLI wiring and UX (`crates/minfer-cli/src/main.rs`)

**Status: implemented (rev 3).** Arguments, commands, prompt and flush all landed (see Revision 3);
process-level tests in `tests/conversation_cli.rs` (three fast + four real-model ignored). Ctrl+C
interruption was postponed by decision point 3 (EOF exits).

- Arguments: `--cnv` `-st` `--system` `-mli` `--color`; the `--cnv` / `--no-template` mutual
  exclusion.
- Slash commands: `/exit` `/clear` `/regen` `/help`.
- The prompt and colours (tty detection); Ctrl+C interruption (needs signal handling — see §9
  decision point 3).
- **The flush discipline**: flush stdout after printing the `> ` prompt and after every output
  segment — the precondition for the piped tests (otherwise L2 deadlocks, see §8.3).
- Tests: a scripted stdin session golden test (greedy + a fixed seed); the answer changes after
  `/regen` (a different seed) without a crash; positions back to zero after `/clear`.

### Phase 3: context overflow + session persistence

**Status: implemented (rev 4).** Truncation + reload (`drop_oldest_turns_until_fits` + a full reload
+ the `TurnOutcome.dropped_turns` warning) and `--session` (JSON save/load + the `load_history`
reload) both landed, see Revision 4. Tests: four unit tests + two `#[ignore]` real-model process
tests (continue after overflow / session round trip).

- Truncation + reload (§5.7); `--session` save/load (§5.8).
- Tests:
  - the truncation as a pure function (drop the oldest turns until it fits, keep the system message);
  - no KV out-of-bounds panic when continuing after overflow;
  - the session round trip: save → load → continue, behaving exactly as without the file.

### Phase 4 (optional): enhancements

- KV context shifting (an allocator region `memmove`) — landed in Revision 5 (§5.7, C2);
- raw interactive mode (`-r`/`--in-prefix`/`--in-suffix`);
- `/read` `/glob` file injection;
- unifying the server and CLI decode loops (extract a shared `src/generate.rs`, adapt the server
  afterwards).

---

## 8. Test strategy

> **llama.cpp does not test its interactive mode automatically**: CI (`ci/run.sh`) runs only a
> single-shot smoke of the CLI with `-no-cnv` (`-n 64 --ignore-eos -p "..."` + `time`), and
> conversation/interactive behaviour is verified by hand (true of both legacy `main.cpp` and the
> current `tools/cli`). "How do you test an interactive session" is therefore where minfer goes
> beyond llama.cpp; this section designs it from scratch.

### 8.1 The layered test architecture

| Layer | Name | Content | Depends on |
|---|---|---|---|
| L0 | pure unit tests | `format_single` diff / newline compensation / prefix fallback, command parsing, the overflow truncation pure function | no model, no IO |
| L1 | state-machine unit tests | a mock `Engine` driving the `Conversation` turn loop, asserting state field by field (§8.2) | no model |
| L1.5 | KV equivalence | an append-only conversation vs one full re-render, comparing layer 0's KV region content (§8.4) | a real model + access to the cache internals |
| L2 | process-level integration | the real binary + a piped stdin script, asserting output and exit code (§8.3) | a real model |
| L3 | golden snapshots | a fixed backend + greedy + seed, compared byte for byte (§8.3) | a fixed model/quantization |
| L4 | cross-validation | CLI (append-only) vs server (full re-render) behave alike (§8.4) | a real model |
| L5 | boundary/robustness | non-UTF-8 input, `\r\n`, very long lines, a small `n_ctx` truncation, mutually exclusive arguments (§8.6) | a real model |
| L6 | signal tests | SIGINT interrupt/exit semantics (unix) (§8.5) | the `libc` dev-dependency |
| L7 | PTY tests | tty behaviour: `--color auto`, `-mli`, prompt synchronisation (§8.5) | `script` or the `portable-pty` dev-dependency |
| L8 | performance smoke | a 2–3 turn session inside CI + the incrementality assertion (§8.4) | a real model |

> The runtime "five crates" constraint binds **runtime dependencies** only; dev-dependencies (`libc`,
> optionally `portable-pty`) are not limited by it — test infrastructure should not hold the binary
> hostage.

### 8.2 L1: state-machine unit tests (the Engine abstraction)

The turn loop must be written against the `Engine` abstraction (a Phase 1 requirement, §7) rather
than calling `forward_cached` directly:

```rust
pub trait Engine {
    /// Returns n_out*nv logits; the real implementation wraps Qwen2Graph::forward_cached.
    fn forward(&mut self, tokens: &[u32], positions: &[usize], n_out: usize) -> Vec<f32>;
}
```

The unit tests inject a programmable mock (constructed from a sequence of logits / output tokens):

| Mock behaviour | Path it covers |
|---|---|
| always returns EOG logits | a normal turn ending: the assistant message is appended, `need_insert_eot=false`, back to input |
| a fixed token sequence, then EOG | stop-string truncation, UTF-8 split across tokens (`incomplete_utf8`), byte accumulation of the assistant text |
| never EOG until `n_predict` runs out | `need_insert_eot=true`, the next turn writes the EOT first (§5.4 invariant) |
| the `/regen` scenario | `turn_pos` rollback + `stream_tokens` truncation + replaying the same user delta |
| the `/clear` scenario | state back to zero, a fresh KV |

Every step asserts how `stream_tokens` / `current_pos` / `turn_pos` / `messages` change. **The whole
state machine is covered without a real model**, and this directly verifies the §5.4 invariant
(`stream_tokens` is the host-side mirror of the KV's content).

### 8.3 L2/L3: process-level integration + golden (the core answer)

Start the compiled binary with `std::process::Command`, write a **scripted session** into a piped
stdin, and read stdout/stderr to EOF:

```rust
// tests/conversation_cli.rs (illustrative)
let mut child = Command::new(env!("CARGO_BIN_EXE_minfer"))
    .args(["--cnv", "--greedy", "--seed", "42", "--color", "off",
           "--n-ctx", "512", MODEL])
    .env("MINFER_DISABLE_MPS", "1")          // pin the CPU backend (golden is backend-dependent)
    .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
    .spawn().unwrap();
// write the scripted input (all at once, or with a sleep between turns to simulate pacing):
//   "hi\nwhat is 2+2?\n/exit\n"
// read the output to EOF -> assert: two assistant outputs, no U+FFFD, exit code 0.
```

The points that matter:

- **Determinism**: `--greedy --seed 42` (temp=0 → argmax, deterministic). **The backend must be
  pinned**: CPU and Metal logits differ by ~1e1 (recorded in AGENTS.md), so greedy can pick a
  different token. Golden runs are generated on the CPU path by default (`MINFER_DISABLE_MPS=1`), and
  Metal runs only the non-golden smoke (non-empty, no U+FFFD).
- **Golden snapshots**: `tests/fixtures/conversation/*.stdout`, compared byte for byte; the bless
  script (`UPDATE_SNAPSHOTS=1 cargo test --test conversation_cli`) updates them deliberately. Golden
  output is sensitive to the model file and its quantization — CI pins the qwen2.5-0.5b-instruct-q4_0
  that `download::resolve` caches (the same file the existing smoke uses).
- **Deadlock and hang protection**: an interactive program must obey the flush discipline (§7
  Phase 2) — not flushing after printing `> ` makes piped tests wait for each other. The test side
  uses `try_wait` in a deadline loop (std only, no `wait-timeout`), and `kill()` plus a failed
  assertion on timeout.
- **All at once vs paced**: deterministic output does not depend on input pacing, so most assertions
  can write the whole script at once; the cases that need "wait for the `> ` prompt, then send the
  next line" belong to L7 (§8.5).

### 8.4 L1.5 / L4 / L8: three targeted correctness tests

**The KV equivalence test (the strongest correctness assertion)**: run the same multi-turn history
down two paths — (a) append-only: incremental prefill/decode per turn; (b) one shot:
`render(messages, false)` prefilled in full. Compare the content of layer 0's K/V regions (an
in-module test reading them through the allocator, or the `kv0_prefill.f32` that
`MINFER_GRAPH_DUMP` writes). Expected bit-identical or ≤1e-6: the same token at the same position is
computed by the prefill graph and by the decode graph, and the structural differences between them
(fused QKV and friends) are already shown not to change the values (AGENTS.md: fused and unfused
decode are bit-identical). **This is the direct way to turn the §5.4 invariant into an executable
assertion**, far stronger than comparing the final text.

**The incrementality assertion (against an O(n²) regression)**: conversation mode prints the number
of tokens it prefilled to stderr each turn ("[turn N] prefill X tokens, generated Y tokens"). The
test asserts that turn K's N equals that turn's delta token count and is ≪ the whole history. That
pins "each turn computes only the increment" and stops a future change from turning it into a full
re-render (correct behaviour, regressed performance).

**Cross-validation against the server**: the same two-turn history, CLI (append-only) vs server (full
re-render, `/v1/chat/completions`), asserting under greedy that the finish_reason agrees, the output
is non-empty and there is no U+FFFD. Behavioural, not bit-level (batching and graph differences); the
document says so.

### 8.5 L6 / L7: signals and PTY

- **SIGINT (`#[cfg(unix)]`)**: the `libc` dev-dependency, `kill(pid, SIGINT)`. Cases:
  - the first SIGINT during generation → no exit, back to `> `, the next turn writes the EOT first
    (behaviour: it continues, answers normally, does not crash);
  - a second SIGINT while idle → exit 130.
- **PTY**: `--color auto` / `-mli` / prompt synchronisation depend on isatty. Two options:
  (a) the system's `script -q /dev/null <cmd>` to give the child a pty (no dependency, shipped with
  macOS and Linux); (b) the `portable-pty` dev-dependency (pure Rust) with a small harness. The MVP
  covers only 2–3 cases: ANSI colour codes appear, `-mli` submits on a blank line, the prompt is
  synchronised before the next input.

### 8.6 L5: the boundary / robustness matrix

| Scenario | Input | Assertion |
|---|---|---|
| blank lines skipped | `\nhi\n` | no empty turn |
| EOF exits | stdin closed on the first turn (Ctrl+D) | exit 0 |
| `\r\n` line endings | `hi\r\n/exit\r\n` | normal (trimmed) |
| non-UTF-8 bytes | `\xff\xfe\n` | no panic; handled as bytes or refused loudly |
| very long line / Chinese / emoji | a mix over several lines | no U+FFFD in the output, no panic |
| `/regen` with no history | `/regen` on the first turn | says there is nothing to regenerate, continues |
| continue after `/clear` | two turns, `/clear`, a new turn | positions at zero, history empty, still answers |
| a small `n_ctx` truncates | `--n-ctx 64` + a long first message + later turns | the truncation warning appears, no KV out-of-bounds panic, it continues |
| `--cnv --no-template` | — | a loud error and exit (mutually exclusive) |
| `-st` single turn | `-st` + one input | exits after one turn |
| `--system` | `--system "..."` | the first render carries the system message (checkable by the golden test) |

### 8.7 Manual acceptance checklist (what automation does not reach)

The feel in a real terminal: prompt/newline/colour rendering, the feel of Ctrl+C inside a terminal,
multi-line paste, `\` continuation, echo of keys pressed during generation. A pre-release checklist,
not part of CI.

### 8.8 Summary

| Layer | Content |
|---|---|
| L0 unit tests (template) | `format_single` diff / newline compensation / prefix fallback / token-level equality (§7 Phase 0) |
| L1 unit tests (conversation) | the `Engine` mock: EOT, turn_pos, the regen rollback, the truncation pure function (§8.2) |
| L1.5 KV equivalence | append-only vs a full re-render, comparing layer 0's KV (§8.4) |
| L2/L3 integration | a piped stdin multi-turn smoke + golden snapshots (§8.3) |
| L4 cross-validation | CLI vs server behaving alike (§8.4) |
| L5 boundary matrix | §8.6 |
| L6/L7 signals and PTY | SIGINT semantics, tty cases (§8.5) |
| Regression | single-shot behaviour unchanged (the README usage); `cargo test` fully green |
| Overflow continuation / `--session` round trip | added in Phase 3 (behavioural assertions) |

---

## 9. Open questions and decision points

> **Implementation status (rev 4):** the decision points below landed in Phases 0–3 and are marked
> ✅; anything unmarked stays as follow-up work.

1. **`--cnv` explicit vs auto-enabled when a template exists** (llama.cpp defaults to auto).
   ✅ Decided: explicit (MVP), keeping single-shot usage compatible; auto can be added later.
2. **Overflow policy**: truncate + reload (✅ implemented, Phase 3) vs KV shifting (✅ implemented,
   Revision 5 / C2) vs refusing outright.
3. **Ctrl+C interruption**: ✅ implemented (Revision 6,
   [#800](https://github.com/yusiwen/minfer/issues/800)): `TurnParams.cancel` +
   `TurnOutcome.cancelled`, the REPL's first Ctrl-C interrupts the turn and the second exits 130.
4. **Whether the decode loop is shared with the server** (extracting `src/generate.rs`): ⚠️ not done —
   the MVP copies the loop skeleton (low risk) and the unification is left to Phase 4.
5. **Session persistence**: ✅ implemented (Phase 3, `--session`: messages JSON only + a full reload,
   no KV stored).
6. **`--cnv` behaviour without a template**: ✅ decided: render through the ChatML fallback
   (`template=None` takes `fallback_chatml_messages`, always available); `--cnv --no-template` is a
   loud error.
7. **EOT insertion policy**: ✅ decided: uniformly "insert whenever EOG was not reached" (to keep the
   §5.4 invariant); the EOG token is decoded into the KV and stop-string tokens are not (see
   Revision 2 notes 2 and 3).
