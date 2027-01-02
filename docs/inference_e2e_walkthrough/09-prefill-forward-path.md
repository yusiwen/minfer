# 09 · Prefill: the first forward

> **Stage**: the graph machinery is ready — build, assign, fuse, allocate,
> execute (docs 05–08) → **this stage: the engine actually calls it, for the
> whole prompt at once, and gets logits back** → the math inside the graph
> ([10 — CPU matmul kernels](10-cpu-matmul-kernels.md),
> [11 — Attention + vec ops + KV](11-attention-vecops-kv.md)) and the first
> sample ([12 — Sampler](12-sampler.md)).
> **Code**: the prefill stage of `src/engine/generate.rs` (:90 `generate`; the
> prefill block is :103–138 and the decode loop :322–394), the call chain
> `src/models/mod.rs::forward_graph_cached` (:265) →
> `src/models/qwen2/mod.rs::forward_graph_cached` (:111) →
> `src/models/qwen2/graph.rs::forward_cached` (:469, a wrapper) →
> `forward_batch` (:493), `src/graph/params.rs` (`GraphParams` :88),
> `src/trace.rs::begin_phase` (:71); the CLI's half is the call and the
> presentation, `crates/minfer-cli/src/main.rs` (call at :1673). Lines verified
> at `cffaaf5cb289bf1fedebc7db5fd853e9c1cb42df` (2026-12-30).

## 1. Background — where this stage sits

Docs 01–04 got your typed prompt turned into a list of integer token ids.
Docs 05–08 built the machinery that can run a transformer *forward pass*
without computing anything. A **forward pass** is one trip through the whole
network: embeddings, then every transformer layer (attention and feed-forward),
then a final projection. The machinery is a **compute graph**: a data structure
that lists every math operation as a node, knows which backend (CPU, Metal,
CUDA) runs each node, where each result lives in memory, and in what order the
nodes execute. It does *not* yet have data to chew on or a caller. This
document is that caller: the prefill stage of `engine::generate`
(`src/engine/generate.rs`), the ~30 lines that say "here are the prompt's token
ids, please run the graph once over all of them, and give me the answer."

The facade boundary is worth naming once, because #763 moved it. Prefill and
the decode loop belong to the engine (`engine::generate`, called by both the
CLI and `Engine::generate`), while `crates/minfer-cli/src/main.rs` keeps only
the presentation: the chat template, the tokenizer, the think-block
highlighter, the `on_prefill` hook that prints the `Prefill:` line, and the
closing stats. A reader following this chapter's loop code lands in
`src/engine/generate.rs`, never in `crates/minfer-cli/src/main.rs`.

The answer has a name: **logits**. The last operation of the network, the
`lm_head` matrix multiply, produces one floating-point score per entry of the
model's **vocabulary** (the list of all tokens the model knows, about 151,936
for the Qwen models). A score is not a probability yet; it is an unnormalized
"how plausible does each next token look" number, where bigger means more
plausible. The sampler (doc 12) turns these scores into one chosen token. For a
512-token prompt the raw scores occupy 151,936 × 4 bytes ≈ 608 KB, roughly half
a megabyte of "opinions" per forward.

This specific forward is called **prefill**. The model reads *all* prompt
tokens in **one** graph execution, computing every token's hidden state and,
importantly, writing every token's K/V (key/value, the attention memory) into
the **KV cache**, the per-layer notepad of past attention states. Contrast that
with **decode**, every later step of generation: *one* new token per forward,
reusing the cached graph. The prefill/decode split is the two-act structure of
the whole engine, and most of this document is about the decisions the boundary
forces: why all prompt tokens go through together, why only the last token's
logits are wanted, why the context size is fixed once for both phases, and why
the logits come back as an owned `Vec<f32>` rather than a borrowed slice.

What would break without this stage working as it does? Three things. If the
prompt went through token-by-token, the engine would stream every weight byte
from memory once *per token* instead of once *per prompt*; prefill would do
hundreds of times more memory traffic for the same arithmetic. If earlier
positions computed full logits too, the biggest matrix in the model would do
512 times more work than needed. And if prefill and decode disagreed about the
KV region size, the cache the prefill just filled would have to be copied, or
silently misplaced, before the first decode step could read it. Each of these
is a design decision with real arithmetic behind it; §2 and §3.3 walk through
them.

One more orientation point. The single-shot CLI path this doc follows is the
*simplest* caller: one sequence, one user prompt, one sample per step. The
conversation REPL (`--cnv`) and the HTTP server (`serve`) call the very same
`forward` with their own bookkeeping (append-only KV, per-slot caches); doc 13
returns to them. Everything here (the prefill block, the params it builds, the
logits it receives) is the shared spine of all three.

## 2. Principle — how it works and why

### 2.1 Four words, defined once: forward, prefill, decode, context

- **Forward pass**: one execution of the graph, tokens in, hidden states
  transformed layer by layer, logits out. minfer runs one forward per
  `GraphParams` shape; the graph itself is cached and replayed (docs 05/13).
- **Prefill**: the *first* forward of a run, feeding all prompt tokens at once
  (`n_tokens` = prompt length). It computes two things at once: the hidden
  state of every prompt position, needed so the last position's prediction is
  informed by all of them, and the K/V entries for every prompt position, which
  become the KV cache's initial content.
- **Decode**: every forward after that. One token in (the one just sampled),
  whose K/V *appends* to the cache and whose logits pick the next token. Same
  graph skeleton, `n_tokens` = 1.
- **Context**: how many token slots the KV cache has room for (`n_ctx`, the CLI
  flag `--n-ctx`, default 4096). It is a *memory* reservation, not a speed
  knob: it decides how long a conversation can grow before the notepad is
  full.

### 2.2 Why a positions vector exists at all

The prefill block starts with one unassuming line:

```rust
let positions: Vec<usize> = (0..input_ids.len()).collect();
```

Prompt token `i` gets position `i`. Why carry that in a vector — can't the
code just *know* that the i-th token of the prompt is at position i? It can't,
and the reason is the central invariant of the graph design (docs 05/07): **KV
positions are data, not structure**. The graph's topology never depends on
*where* in the cache a token lands. Instead, every execution fills a
`positions` input buffer, and three different kernels read it as ordinary data:

- the `kvcache_store` nodes use it to decide *which KV rows to write*: position
  `p` writes row `p` of the layer's K and V regions;
- the `attn` node uses it for **causal masking**: token `t` may attend only to
  positions `0..=pos[t]` (the builder's own words: "`pos` carries the per-token
  write positions (I32 input), needed for causal masking (`vl = pos[t]+1`)",
  `builder.rs:`);
- the `rope` nodes use it as the rotation angle's input (RoPE means rotary
  position embedding, and position determines the angle; doc 11).

This indirection is what lets *one* graph topology serve prefill *and* decode.
Prefill fills `positions` with `0, 1, 2, …, nt-1`; the decode loop fills it with
one running number (`current_pos`, starting at the prompt length,
`src/engine/generate.rs:162`, and incrementing per step, `:392`). If positions
were instead baked into the topology (say, attention shaped to read exactly
`n_past + nt` cache rows), the graph would have to be rebuilt on *every* decode
step, because `n_past` changes every step, and the params-only reuse scheme of
doc 05 §2.7 would collapse. The positions vector is the price of reusability,
paid in a few bytes of input data.

There is a second, subtler payoff. Decoupling *slot* from *loop iteration* means
the slot need not equal "how many tokens came before in this call". The
conversation path (doc 13) re-prefills a new user turn at positions that
continue from the previous turn, and the server (one `GraphCache` per slot)
gives each slot its own position range. Same graph, different data.

### 2.3 One forward for the whole prompt — the parallelism argument

The obvious naive design is to run the graph once per prompt token, feeding it
tokens `0..=i` each time: token-by-token prefill. minfer (like llama.cpp) does
the opposite: **one** forward with `n_tokens = nt`. The reason is arithmetic
about what a matmul *is*.

Every weight matrix in the model is read from memory during any forward; that
part is unavoidable, because the weights are the model. The question is how
much *useful work* each byte of weight buys. In a decode-shaped forward
(`nt = 1`), each weight byte participates in exactly one multiply-accumulate
for the one token being processed, so the forward is dominated by *reading the
weights*, not by math. In a prefill-shaped forward (`nt = 512`), the same
weight byte is reused for all 512 columns of the activation matrix: 512
multiply-accumulates per weight element. Same memory traffic, 512× the
arithmetic. In roofline language, decode is **memory-bandwidth-bound** (the
bottleneck is streaming the weights), while prefill is **compute-bound** (the
bottleneck is throughput in the arithmetic logic units (ALUs) and SIMD (single
instruction, multiple data) lanes, which are now saturated). That single ratio,
arithmetic
per weight byte scaling with `nt`, is why prefill throughput is measured in
thousands of tokens/second and decode in hundreds on the same hardware, and why
docs 10/14 build their kernel strategies directly on this split.

Token-by-token prefill would throw that away: 512 sequential decode-shaped
forwards would stream the weights 512 times. Concretely, for Qwen2.5-0.5B
(weights total ≈ 0.5 × 10⁹ elements, mostly in quantized matmul weights), one
batched 512-token prefill reads each weight element once and does ≈ 2.6 × 10¹¹
multiply-accumulates (≈ 5 × 10¹¹ floating-point operations). The token-by-token
version does the same math but pays
512× the weight traffic, and *then* could not beat the batched version even
with infinite bandwidth, because each of the 512 walks also repeats the
per-node dispatch overhead of a 440-node graph (doc 05's census) 512 times.

Two more dividends of batching, beyond bandwidth:

1. **The KV cache is filled in one pass.** The `kvcache_store` nodes write
   all `nt` positions contiguously (`0..nt`) in the same execution that
   computes attention over them. Token-by-token would interleave 512 store
   passes with 512 attention reads, with no benefit: attention for token
   `i` needs exactly the rows `0..=i`, which are all available in the batched
   version the moment each layer's store node runs (build order guarantees
   store-before-attention, doc 08).
2. **One build/assign/fuse/allocate for the prompt.** Each distinct
   `GraphParams` pays the graph-build pipeline once (doc 05 §2.7). One
   prefill forward is one build; the decode graph that follows is a *second*
   build (because `n_tokens` changed), and then hundreds of decode steps replay
   it for free.

The costs of batching are real but bounded. Activation buffers scale with `nt`:
a hidden-width buffer on 0.5B is 896 × nt × 4 B ≈ 1.8 MB at `nt = 512`
(doc 07 §2.3). Attention grows quadratically, because every token scores
against every earlier token, `O(nt²)` per layer (doc 11). Both are why real
engines *chunk* very long prompts into batches; minfer's CLI keeps the simple
one-shot shape and relies on `n_ctx` clamping (§2.5) to keep the problem
bounded.

### 2.4 Why only the last token's logits (`n_out = 1`)

The prefill forward's fourth argument is `n_out`, and `engine::generate` passes
`1` (`src/engine/generate.rs:128`). This is the tail-row optimization whose *topology* doc 05
§2.8 built; here is the *why*.

A transformer is **causal**: token `t`'s hidden state is computed only from
tokens `0..=t`. One consequence surprises people the first time: the forward
pass could, in principle, produce a "next-token prediction" for *every* prompt
position, so position 17's logits predict token 18, and so on. But during
prefill we already *know* what token 18 is, because it is sitting in the prompt
(positions 18..nt-1 are the prompt itself). Training uses those predictions as
the learning signal; **inference does not need them**. The only position whose
continuation is genuinely unknown is the **last** one. So the single-shot path
requests `n_out = 1`: one row of logits, for one token, the last.

What does `n_out = 1` change? Doc 05 §2.8 drew the line not at lm_head but one
layer earlier. After the last layer's attention output projection, two
`get_rows` nodes select the tail `n_out` rows of the attention output *and* of
the residual. Everything after that — the last feed-forward network (FFN) block,
the final residual add, the final RMSNorm (root-mean-square normalization), and
the lm_head — runs on `n_out` rows instead of `nt`. The row indices themselves
arrive via a third input node, `tail_ids`, filled with `[nt-n_out .. nt)` before
execution: again data, not structure. The saving is the largest single-matrix
win in the graph. For a 30-token 0.5B prompt, full-`nt` lm_head costs
30 × 896 × 151936 ≈ 4.1 × 10⁹ multiply-accumulates; the last-row-only version
costs 1.4 × 10⁸, 30× less on the widest matrix in the model (doc 05 §2.8
measured the whole-graph effect at ~+55% prefill throughput).

Worth pausing on why `n_out = 1` is *safe* here and not a general-purpose
setting: it is a property of **single-shot generation**. The engine keeps
`n_out` as a `GraphParams` field precisely because other callers want more. A
trainer computing loss over all positions would pass `n_out = nt` (and the
graph would keep every row), and the graph's own fallback (`forward_batch`,
`graph.rs:`) handles the `n_out == nt` case with the same code path.
`engine::generate`'s choice is the degenerate, cheapest corner of a general
mechanism; a caller of `advanced`'s `forward` can take another corner.

### 2.5 Sizing the context once for both phases

Right before the forward call, `src/engine/generate.rs` computes:

```rust
let ctx = p.n_ctx.max(p.tokens.len());
```

and passes that single number to *every* forward of the run — prefill at
`src/engine/generate.rs:128`, each decode step at `:384`. The comment above it
(`:109-115`) records the three facts that make this the right shape:

1. `n_ctx` **sizes the graph's KV regions**. The allocator carves each layer's
   K and V regions as `row_elems × n_ctx` words (the engine's `KvFormat`:
   `n_kv_embd` for f32/f16, narrower for packed Q8_0), once (doc 07 §2.5). It
   is *not* the model's `max_seq_len`: using that unconditionally was the 12 GB
   lesson of `docs/PERF-QWEN3-4B-VS-LLAMACPP.md` §2: a 10-token prompt
   reserved 12.1 GB of KV and paid a 3× first-token Metal submit tax.
2. It **never shrinks below the prompt length** (`max`): the prompt itself
   needs `nt` KV slots, positions `0..nt`, and the decode loop continues at
   `current_pos = p.tokens.len()` (`src/engine/generate.rs:162`) — if `ctx <
   prompt len`,
   the very first decode position would overflow the regions.
3. The **engine** caps it at `max_seq_len`
   (`p.n_ctx.max(p.tokens.len()).min(model.max_seq_len())`,
   `src/engine/generate.rs:116`): a prompt longer than the model was trained for
   is capped at the model's own limit, the same way llama.cpp clamps. There is
   no second clamp inside the model; that wrapper was deleted with #799. The
   chain is: CLI requests → `max(prompt)` floors it → `min(max_seq_len)` caps
   it. One number survives.

The byte arithmetic for that number (per token of context headroom; the
regions are f32):

```
per token, per layer : 2 regions (K + V) × n_kv_embd × 4 B
Qwen2.5-0.5B         : 2 × 128  × 4 B = 1 KB/layer × 24 layers =  24 KB/token
  at n_ctx 4096      : 24 KB × 4096 ≈ 96 MB total (doc 07 §2.5's ≈100 MB)
Qwen3-4B             : 2 × 1024 × 4 B = 8 KB/layer × 36 layers = 288 KB/token
  at n_ctx 4096      : 288 KB × 4096 ≈ 1.2 GB   (doc 01 §2.4; doc 07 §2.5)
  at max_seq_len 40960 (the old bug):          ≈ 12.1 GB  (!)
```

Now the *once* part, the design question hidden in the comment's last line
("Computed ONCE so prefill and decode size the same KV regions"). Suppose
prefill passed `max(4096, prompt=512)` = 4096 but the decode loop recomputed
with some other value. Two failure modes, both bad:

- **A larger decode `n_ctx` would be silently ignored.** `ensure_kv` sizes
   each region on **first use only** and returns the existing pair thereafter
   (doc 07, excerpt 5: "The region is also sized on *first use only*: if a
   later graph asked for a different size, it would silently get the old
   buffer"). The decode graph would *declare* bigger regions (`kvcache_store`
   shape `[n_kv_embd, n_ctx]`) but write into the small ones — an
   out-of-bounds write waiting for a long generation.
- **A smaller decode `n_ctx` would trip the pre-flight assert.**
  `forward_batch` asserts `max(positions) < n_ctx` (`graph.rs:`) after the
  prefill already filled positions `0..512`. That is loud, but it is a crash
  the design made unnecessary.

There is a third reason, about *work* rather than safety: `n_ctx` lives inside
`CParams`, which is part of the reuse identity (`params_match`, doc 07 §2.8),
so any change forces a graph rebuild. During a rebuild the graph is replaced,
but the allocator, and with it the KV regions and their freshly written prefill
contents, is kept (doc 07 §2.5). Identical `n_ctx` therefore buys the best
possible outcome: the prefill→decode transition rebuilds the graph (because
`n_tokens` changed 512 → 1), the regions survive untouched, and decode's very
first attention reads exactly the rows prefill wrote. Zero copies, zero
refills.

### 2.6 What comes back: an owned `Vec<f32>`, moved not copied

`forward` returns `Vec<f32>`: the logits of the last `n_out` tokens,
concatenated in token order. For `n_out = 1` that is exactly one row of
`n_vocab` f32 values, 151,936 × 4 B ≈ 608 KB on 0.5B/Qwen3. (The code comment
says "607 KB"; 151,936 × 4 = 607,744 bytes, the same number by a different
rounding choice.)

Where the bytes travel is worth tracing, because it explains the *owned*
return type. Inside `forward_batch`, after `execute` returns, the logits
live in the graph's output buffer, a pool buffer owned by the allocator
(doc 07). The engine copies them out exactly once:

```rust
let logits = alloc.copy_to_cpu(graph.outputs[0]).expect("logits buffer");
// R3-A2: the buffer is always exactly n_out*nv (G3-reduced, or
// n_out == nt) — skip the redundant full-logits clone.
if logits.len() == n_out * nv { logits } else { logits[..n_out * nv].to_vec() }
```

(`graph.rs:`.) That one copy is unavoidable: the pool buffer will be
overwritten by the *next* forward's lm_head (the allocator pins it only for the
duration of one execute, doc 07 §2.2), so the caller must own its own copy
before the next step. What the design *avoids* is every copy after that.
`copy_to_cpu` already returns a `Vec` sized exactly `n_out × nv`; the `else`
branch, the slice-and-`to_vec()` second copy, is dead on the G3-reduced path,
and the comment records its removal as R3-A2. From there the value travels by
**move**, Rust's zero-byte ownership transfer:

```rust
let logits = model.forward_graph_cached(&p.tokens, &positions, 1, ctx, cache);  // owned Vec, generate.rs:128
let last_logits: Vec<f32> = logits;      // move, generate.rs:132
...
let mut logits = last_logits;            // move into the decode binding, generate.rs:154
...
let sampled = sampler::sample_with_config(&mut logits, ...); // borrow, mutate in place
...
logits = model.forward_graph_cached(&[sampled.token_id], &[current_pos], 1, ctx, cache); // move again, generate.rs:384
```

The decode loop's comment (`src/engine/generate.rs:376-377`) states the stakes: *forward()
returns n_out\*nv logits (n_out=1 for single-token decode, exactly n_vocab),
so move the Vec in place instead of copying 607 KB/token.* At ~300 decode
tokens/second, an extra 608 KB copy per token would be ~180 MB/s of pure
`memcpy`, a measurable tax on a loop that is already memory-bound. The
borrowed-slice alternative (`forward` returning `&[f32]` into the pool buffer)
is not viable for a second, harder reason. The borrow would pin the allocator
for as long as the caller holds the logits, but the very next statement needs
`&mut` access to run the next forward, and the borrow checker forbids the loop
outright. Even ignoring the checker, the pointed-to buffer is recycled by the
next execute, so a held slice would read *garbage* (the next token's logits, or
whatever the pool put there). Owned-at-the-boundary is the minimal-copy,
borrow-checker-friendly shape: exactly one copy per forward (pool → caller),
zero after that. Doc 13 picks this thread up from the decode side.

## 3. Implementation

### 3.1 Data in / data out

**In** (what the prefill block holds when it calls `forward`):

- `input_ids: Vec<u32>`: the tokenized prompt from doc 04; becomes the
  `token_ids` input node, shape `[nt, 1, 1, 1]`, typed `I32` (carried as f32
  bit patterns, doc 07 §2.6).
- `positions: Vec<usize>`: `0..nt` (§2.2); becomes the `positions` input
  node, same shape.
- `n_out = 1`: the tail-row count (§2.4).
- `ctx = max(p.n_ctx, nt).min(max_seq_len)`: the KV region width for the
  whole run (§2.5); the CLI's `params.n_ctx` defaults to 4096
  (`crates/minfer-cli/src/main.rs:121`).
- `kv_cache` — **gone (#252)**. Until [#252] the call passed a legacy
  `KVCache` the CLI created at load; the graph path always **ignored** it (the
  callee bound it as `_kv`), and the graph owns KV in its persistent regions.
  [#252] deleted the argument, the type, and that construction (doc 03).
- The model itself: hparams and weight tensors, registered by name in the
  allocator's registries (doc 03).

**Out:**

- `Vec<f32>` of `n_out × n_vocab` = `1 × 151936` logits: the last prompt
  token's unnormalized scores over the vocabulary (§2.6). On the graph path
  this is one `copy_to_cpu` out of the output buffer, owned by the caller.
- **A filled KV cache**: the second, invisible output. Every layer's K and
  V regions now hold rows `0..nt` (written by the `kvcache_store` nodes),
  which every subsequent decode step reads. Nothing is returned for it; the
  regions live in the `GraphCache`'s allocator and simply persist (doc 07).
- A wall-clock `prefill_time` covering the whole call, including the
  one-time graph build, backend assignment, allocation, and (on Metal) the
  first-submit setup cost (§3.2, timing calibers).

### 3.2 Key code

#### The prefill stage (`src/engine/generate.rs:90-138`)

The CLI builds `GenerateParams`, hands in the tokenizer and two closures, and
calls `engine::generate` (`crates/minfer-cli/src/main.rs:1673`). Everything
below happens inside that call, in the engine rather than the CLI:

```rust
pub fn generate(
    model: &dyn ModelDef,
    tokenizer: &Tokenizer,
    mut spec: Option<&mut SpecEngine>,
    p: &GenerateParams<'_>,
    cache: &mut GraphCache,          // caller-owned; not a process global (#799)
    emit: &mut dyn FnMut(&[u8]),
    on_prefill: &mut dyn FnMut(&[f32], f64),
) -> GenerateOutcome {
    /* … outcome flags, prefill stopwatch … */
    let infer_start = std::time::Instant::now();
    let positions: Vec<usize> = (0..p.tokens.len()).collect();
    // n_ctx (--n-ctx, default 4096) sizes the graph KV regions — NOT the model's
    // max_seq_len … It never shrinks below the prompt length, and it is capped
    // at the model's positional limit here. Computed ONCE so prefill and decode
    // size the same KV regions.
    let ctx = p.n_ctx.max(p.tokens.len()).min(model.max_seq_len());
    let trace_on = crate::trace::enabled();
    if trace_on {
        crate::trace::begin_phase("prefill");
    }
    // The target's KV lives in the caller's cache, so the speculative verify
    // rounds and the decode step below reuse the same regions.
    let logits = model.forward_graph_cached(&p.tokens, &positions, 1, ctx, cache);
    if let Some(sp) = spec.as_mut() {
        sp.prefill(&p.tokens, ctx);
    }
    let last_logits: Vec<f32> = logits;
    if trace_on {
        crate::trace::attach_step(&last_logits);
    }

    let prefill_time = infer_start.elapsed();
    on_prefill(&last_logits, prefill_time.as_secs_f64());
    /* … the decode loop follows (doc 13) … */
```

Segment by segment, with the names the engine uses (`p.tokens` is the CLI's
`input_ids` after tokenization):

- the `infer_start` line starts the prefill stopwatch after tokenization, so
  the tokenize cost is *not* in the prefill number;
- the `positions` line builds `0..nt` (§2.2);
- the comment block (`:105-115`) documents `n_out` (and its llama.cpp analogue
  `inp_out_ids`), the `n_ctx` sizing policy, and the compute-once rule; the
  next line applies the double clamp (§2.5);
- the `trace_on` block (`:120-124`) opens the `prefill` phase; it is
  `MINFER_TRACE` only, with one env read per run, hoisted;
- **the `forward_graph_cached` call is the stage itself**: one call, all prompt
  tokens, `n_out = 1`; the speculative branch at `:129-131` only prefills the
  draft, while the target's KV sits in the caller's cache for the verify rounds;
- `last_logits` renames the result and, under `trace_on`, attaches its top-5 to
  the prefill step (`:132-135`);
- `on_prefill` (`:137-138`) hands the logits and the elapsed time back to the
  caller. The CLI prints `Prefill: …` there
  (`crates/minfer-cli/src/main.rs:1570-1576`) and, with `--dump-graph`, exits
  after exporting the graph (`crates/minfer-cli/src/main.rs:1577-1646`).

The `println!` that used to sit at the end of this block is now the caller's
closure, which is the point of the split: the engine times the prefill, and
the caller decides what to print.

#### The call chain — four hops, one delegation each

`src/engine/generate.rs:128` calls through the architecture-agnostic trait
object (`Box<dyn ModelDef>`), so the static type knows nothing about Qwen. Each
hop adds exactly one concern:

```
call chain — generate.rs:127  model.forward_graph_cached(&p.tokens, &positions, 1, ctx, cache)
  │            trait method (models/mod.rs:265): the architecture-agnostic
  ▼            signature; the caller owns `cache` and guarantees positions[i] < n_ctx
qwen2/mod.rs:111   impl ModelDef for Qwen2Model
  │            one line: graph::Qwen2Graph::forward_cached(self, tokens, positions, ...)
  ▼
qwen2/graph.rs:469  forward_cached — a short wrapper: one sequence *is* a
  │            one-sequence batch, so it builds `Batch::single(tokens, positions)`
  ▼            and delegates
qwen2/graph.rs:493  forward_batch — the real work (below): build → fill → execute → read
```

The trait exposes two forwards (`models/mod.rs:265,283`). `forward_graph_cached`
takes an explicit `&mut GraphCache`, and `forward_batch` takes a `Batch` for
several sequences. There is no `forward` or `forward_graph` any more; both were
removed when the batch path and the caller-owned cache took over (#799). The
CLI calls `forward_graph_cached` and lands in the same `forward_batch`: one
forward-pass implementation, not one per caller.

#### `forward_batch`: the build → fill → execute → read pipeline
(`src/models/qwen2/graph.rs:` — the condensation below keeps the
pipeline order and elides the batch bookkeeping with `/* … */`)

```rust
    pub fn forward_batch(model: &Qwen2Model, batch: &Batch, n_out: usize,
                         n_ctx: usize, cache: &mut GraphCache) -> Vec<f32> {
        if let Err(e) = batch.check() { panic!("forward_batch: {e}"); }
        let (tokens, positions) = (&batch.tokens, &batch.positions);
        let nt = batch.len();
        let out_rows = batch.out_rows(n_out);      // one row per sequence
        let n_out = out_rows.len();
        /* explicit_span: is causal `positions` exact for this batch? Read from the
           KV reservations — a second sequence, or a non-zero start, needs the
           explicit span; kv_map: does this device gather cell runs? Both come from
           the *batch*, never GraphParams: the sequence count is data (A7/E2), so it
           is not part of the reuse identity */
        debug_assert!(n_out <= nt);
        // Out-of-range positions would write past the KV regions (which are
        // sized n_kv_embd * n_ctx): fail loudly instead of corrupting memory.
        if let Some(&maxp) = positions.iter().max() {
            assert!(maxp < n_ctx, "position {maxp} exceeds n_ctx {n_ctx} ...");
        }
        /* metal_on / cuda_on: device present AND every weight registered —
           all-or-nothing GPU participation (docs 03/14/15), from Self::device so
           the builder and the server's batching default cannot disagree */
        let params = GraphParams {
            n_tokens: nt,
            n_out,
            gtype: if nt == 1 { GraphType::Decode } else { GraphType::Prefill },
            cparams: CParams { n_ctx, flash_attn: false, explicit_span, kv_map,
                               gpu: metal_on || cuda_on,
                               gpu_layers: if gpu { model.offload.plan.gpu_layers } else { 0 },
                               fuse_qkv: nt == 1 && gpu && (cuda_on || !explicit_span) && ...,
                               fuse_ffn: nt == 1 && gpu && ...,
                               kv_format: model.kv_format },
            weights_version: 1,
        };
        // hand this engine's resolved format to the allocator's CPU kernels (C4)
        cache.alloc().set_kv_format(model.kv_format);
        if !cache.try_reuse(&params).expect("re-map onto a cached graph") {
            /* Self::build → register weights → assign_backends → FusionPass →
               alloc_graph → cache.replace_graph (docs 05-08).
               MINFER_REBUILD_TRACE=1 prints the rebuild cost */
        }
        let (graph, alloc) = cache.current().unwrap();
        // refresh input data (positions/ids are data, not topology)
        alloc.fill_input_i32(graph, "token_ids", &ids).unwrap();
        alloc.fill_input_i32(graph, "positions", &pos).unwrap();
        /* fill_batch_inputs(graph, batch): one call that marks each sequence's
           written rows, fills the sequence ids and resolves every query's
           attention span from the cell store — so the ids and the kernels'
           windows cannot disagree (C2/E1/E2) */
        if graph.inputs.iter().any(|&i| graph.node(i).name == "tail_ids") {
            alloc.fill_input_i32(graph, "tail_ids", &out_rows).unwrap();
        }
        let sched = BackendScheduler::new();
        sched.execute(graph, alloc).unwrap();
        /* MINFER_GRAPH_DUMP block omitted (logits + KV dumps for debugging) */
        let logits = alloc.copy_to_cpu(graph.outputs[0]).expect("logits buffer");
        if logits.len() == n_out * nv { logits } else { logits[..n_out * nv].to_vec() }
    }
```

This is the whole "call side of the graph machinery" in one function, and it
is worth reading as five beats:

1. **Pre-flight: the batch, then the window** (src/models/qwen2/graph.rs:493-535).
   `batch.check()` refuses an inconsistent composition; `explicit_span` and
   `kv_map` are read from the KV reservations rather than guessed from the
   params; and every position must be `< n_ctx` (src/models/qwen2/graph.rs:530-535),
   the loud version of the KV-overflow check that the store kernel also enforces
   (doc 07 §3.2, excerpt 8). The sequence count is *data*: a second sequence
   changes no topology, which is what lets one graph serve a single prompt and a
   batch (A7/E2).
2. **GraphParams construction** (src/models/qwen2/graph.rs:554-611): every field
   is derived from the call's arguments plus device availability. This is the
   prefill graph's birth certificate. For a 512-token CPU prompt:
   `n_tokens = 512`, `n_out = 1`, `gtype = Prefill`, `cparams = { n_ctx: 4096,
   flash_attn: false, explicit_span: false, kv_map: false, gpu: false,
   gpu_layers: 0, fuse_qkv: false, fuse_ffn: false, kv_format: <this
   engine's> }`. Note the fusion flags are `nt == 1 && gpu`: the decode
   fusions of doc 05 §2.6 are **off** during prefill by construction. They pay
   off at `nt = 1` only, and their being params-derived is what keeps fused and
   unfused graphs reproducible (and A/B-able via `MINFER_NO_FUSE_QKV=1`).
   `fuse_qkv` carries one condition `fuse_ffn` does not
   (`cuda_on || !explicit_span`, C6/S3): the fused epilogue stores K/V at the
   allocator-resolved cell, which Metal's single-host-`pos` store cannot do
   yet.
3. **Reuse-or-build** (src/models/qwen2/graph.rs:616-662): `try_reuse` compares
   the params against the cached graph (doc 05 §2.7). On a mismatch, which for a
   single-shot run happens exactly twice, at the prefill call and at the first
   decode call, `Self::build` runs the full build → assign → fuse → allocate
   pipeline, and `replace_graph` swaps the graph in *keeping the allocator*
   (hence the KV regions).
4. **Fill inputs, execute** (src/models/qwen2/graph.rs:664-703): the input
   buffers are overwritten with this step's data, by *name*, because node ids
   shift between rebuilds while names do not. `fill_batch_inputs` writes the
   per-sequence ids and resolves each query's attention window in the same call,
   and refuses a store position inside a prefix the sequence lends (the #837
   backstop, ADR-0083). `tail_ids` carries the output rows, and then the
   scheduler walks the nodes (doc 08). `execute` returning `Ok(())` is the
   guarantee that every buffer, logits included, holds its final value
   (doc 08 §2.4).
5. **Read the output** (src/models/qwen2/graph.rs:768): one `copy_to_cpu` of the
   output buffer, returned as an owned `Vec` (§2.6). For a batch it holds one
   row per sequence, in batch order (`Batch::out_rows`, `src/graph/batch.rs:`).

#### `GraphParams` → topology: what each field changes

Doc 05 established the mapping; here is the prefill-relevant digest, with
the field's home in `params.rs`:

| Field (`params.rs`) | Prefill value (CLI) | Topology effect (doc 05 §) |
|---|---|---|
| `n_tokens` | prompt length | every activation shape's `nt`; decode-fusion gates read `nt == 1` |
| `n_out` | 1 | tail `get_rows` pair after the last attention projection (§2.8); the whole output stack runs on 1 row |
| `gtype` | `Prefill` | part of the reuse identity; with `nt` it names the graph class (§2.6) |
| `cparams.n_ctx` | `max(--n-ctx, prompt)` | KV store/load node shape `[n_kv_embd, n_ctx]` → region size (doc 07 §2.5) |
| `cparams.explicit_span` / `kv_map` | false (one sequence, starting at cell 0) | causal `positions` vs. the explicit `[lo, hi)` span vs. a list of cell runs — the read-window shape (doc 07 §1; C8b) |
| `cparams.gpu` | false (CPU) / true | backend-assignment eligibility — `Cuda`/`Metal` claim nodes only when every weight is registered |
| `cparams.gpu_layers` | 0 / the load's offload plan | which blocks the device holds; the assignment is topology, so the plan is a param (E5, `docs/MEMORY-POLICY-DESIGN.md` §2) |
| `cparams.kv_format` | this engine's resolved `KvFormat` | every KV node's cell width and the store/attention dispatch, so a graph built for one format is never reused for another (C4, ADR-0006) |
| `cparams.fuse_qkv` / `fuse_ffn` | false (`nt > 1`) | decode-only fused topologies; prefill builds the plain matmul+rope+store skeleton |
| `weights_version` | 1 | invalidates reuse if weights change (future LoRA/reload hook) |

(`src/graph/params.rs`; `GraphType` L19, `CParams` L30, `GraphParams` L88,
98 lines total. The module doc's first line is the invariant: these are "the
ONLY inputs to graph reuse". The batch's composition (sequence count, cell
rows, attention windows) is deliberately *not* here: it is data, refilled per
forward (A7/E2).)

#### The trace phase boundary (`src/trace.rs:` L70; opened from
`src/engine/generate.rs:123`, `:157`)

```rust
/// CLI: mark the start of a phase (prefill / decode). Repeated calls within the
/// same phase are no-ops; a kind change starts a new phase.
pub fn begin_phase(kind: &str) {
    let mut t = trace().lock().unwrap();
    match t.phases.last() {
        Some(p) if p.kind == kind => {}
        _ => t.phases.push(Phase { kind: kind.into(), steps: Vec::new(), graph: None }),
    }
}
```

`begin_phase("prefill")` opens a `Phase` record. The scheduler then appends one
`Step` per `execute()` call (`begin_step`, called from the scheduler: prefill is
*one* step, and each decode forward adds one more), and
`attach_step(&last_logits)` (`src/engine/generate.rs:133-135`, `src/trace.rs:130`)
staples the prefill logits' top-5 `(token_id, probability)` pairs onto that
step. The JSON export (`trace.rs::finish`) embeds the prefill-phase graph, so
the viz page can show the whole prefill execution node by node. Note where the
phase *naming* lives: `engine::generate` opens the two phases by name
(`prefill`, then `decode`), the trace module owns the human-facing labels, and
`GraphType` is the graph's own machine-facing class. Before #763 S6b the naming
was the CLI's; the move put it beside the loop it describes.

#### The timing calibers (`src/engine/generate.rs:103`, `:137`, `:159`; prints in
`crates/minfer-cli/src/main.rs:1571-1576`, `:1748-1766`)

Three stopwatches and three printed calibers, and the differences between them
are the point:

```rust
    let prefill_time = infer_start.elapsed();       // generate.rs:137 (started :103)
    on_prefill(&last_logits, prefill_time.as_secs_f64()); // → the caller's print

    let gen_start = Instant::now();                 // generate.rs:159, "pure-decode start"
    ...
    let decode_secs = gen_start.elapsed();          // generate.rs:401
    // CLI (src/main.rs:1748-1766): Generated = generated / decode_secs,
    // Total = (prompt + generated) / (prefill + decode) — the two calibers.
    println!("Generated: {} tokens in {:.2}s ({:.1} tok/s)", ...); // src/main.rs:1755-1760
    println!("Total:     {} tokens in {:.2}s ({:.1} tok/s)", ...); // src/main.rs:1761-1766
```

- **Prefill** = prompt tokens ÷ wall time of the single prefill forward. It
  *includes* the one-time costs of the run: graph build, backend assignment,
  allocation, and on Metal the first-submit setup (the 3× first-token tax of
  doc 07 §3.3). Long prompts amortize it; a 1-token prompt measures mostly
  setup.
- **Generated** = generated tokens ÷ decode-only wall time (`gen_start`,
  `src/engine/generate.rs:159` → `:401`). This is the llama.cpp/llama-bench
  **"Generation"** caliber: steady-state speed, the number people mean by
  "tok/s". It includes the sampler and streaming write per token, which is why
  `MINFER_TIMING` exists to split it further (§4).
- **Total** = (prompt + generated) ÷ (prefill + decode), the blended caliber
  llama.cpp prints as its "Total" line; dominated by whichever phase has more
  tokens.

Why split the calibers at all, rather than report one honest number? Because
the two phases are bottlenecked by *different* resources, and one blended
number hides both. Prefill is **compute-bound** (§2.3): every weight byte is
reused for `nt` multiply-accumulates, so throughput scales with ALU/SIMD
throughput and kernel efficiency. GPUs love it, and that is where int8 MMQ
prefill (doc 15) pays. Decode is **memory-bound**: each token streams the
entire weight set from memory to do only `2 × n_params` flops with it, so
throughput tracks memory bandwidth, not arithmetic. A hardware or kernel change
(say, faster dot products) moves prefill a lot and decode barely; a memory-side
change (quantization, bandwidth) moves decode and barely touches prefill.
Reporting them separately is what makes such measurements interpretable, and
`minfer bench` (§4) adopts llama-bench's `pp`/`tg` test split for exactly this
reason (`bench.rs:`: "pp\<P\>: prefill-only … tg\<T\>: prefill P context tokens
(untimed setup), then time the decode").

### 3.3 Design choices (why this shape and not another)

**Q1: Why process ALL prompt tokens in ONE forward instead of token-by-token?**
§2.3 gave the bandwidth argument; the full tally has four legs:

1. *Amortized weight traffic.* One batched forward reads every weight byte
   once and reuses it for all `nt` tokens' math, so each weight element feeds
   `nt` multiply-accumulates instead of 1. Token-by-token multiplies the
   dominant cost of decode-shaped work by `nt` for zero extra information.
2. *One graph build.* The build → assign → fuse → allocate pipeline runs
   once per distinct `GraphParams`; token-by-token would run it `nt` times, or
   force one graph to serve growing `nt`, which violates the
   topology-=-f(params) reuse identity.
3. *KV filled in one pass.* The `kvcache_store` nodes write positions
   `0..nt` contiguously in the same execution, and build order guarantees each
   layer's store precedes its attention (doc 08 §2.1). The batched attention is
   also the natural shape for the causal-mask kernel: token `t` reads rows
   `0..=pos[t]` of a region that is already there.
4. *Parallelism inside the kernels.* Wide matmuls (`[out, nt]` outputs,
   doc 05 §2.4's shape convention) give SIMD lanes and GPU threadgroups
   `nt` columns of independent work: the difference between a GEMV (general
   matrix-vector product; one token, bandwidth-bound) and a GEMM (general
   matrix-multiply; many tokens, compute-bound). This is precisely why prefill
   on CUDA uses a different kernel family (int8 MMQ) than decode (MMVQ),
   doc 15.

The alternative was rejected on measurement, not taste. llama.cpp made the same
choice, and minfer's own fusion A/B numbers (doc 05 §2.6) show how even
*decode*-side batching decisions are gated by measurements. Prefill batching is
the same discipline applied where the win is 100×, not 10%.

**Q2: Why only the last token's logits?** §2.4 gave the causality argument;
in design terms: for an autoregressive *generator*, every prompt position
except the last has a known continuation (it is in the prompt), so computing
logits for them buys nothing a single-shot run can use. The `n_out` mechanism
generalizes to any tail count; `n_out = nt` restores full logits and is the
code's own fallback path (`graph.rs:`). Choosing `1` is therefore a *caller
policy*, not an engine limitation: the engine still offers every row to callers
who want them (trainers, scoring tools). The placement of the cut *after the
last attention projection* (not at lm_head) is doc 05's §2.8 refinement.
Everything downstream of the tail select (last FFN, final norm, lm_head)
shrinks with it, and the measured effect was ~+55% prefill throughput on 0.5B.

**Q3: Why is `n_ctx` sized once for both phases?** §2.5 gave the failure modes;
the principle underneath is that the KV regions are **process-lifetime state**,
allocated on first use inside an allocator that outlives every graph
(doc 07 §2.8). Their size is therefore a *run-level* decision, not a
*phase-level* one, and the only run-level facts available are the CLI flag and
the prompt length. Sizing per phase would either silently reuse the first
phase's regions (too small, so corruption on later positions) or force a region
reallocation (a full KV copy, or a loss of everything prefill just wrote; the
cache *is* the run's memory). One number, computed once from
`max(CLI, prompt)` and capped by the model, is the smallest contract that makes
"prefill fills, decode appends" work with zero copies.

**Q4: Why does `forward` return owned `Vec<f32>` instead of a borrowed
slice?** §2.6 gave the mechanics; the ownership-shaped summary:

1. *The pool buffer's lifetime is shorter than the caller's need.* The logits
   buffer is pinned for one execute (doc 07 §2.2), and the next forward
   overwrites it. A borrowed return would hand the caller a reference into
   memory whose contents are dead by the time the loop iterates.
2. *The borrow checker agrees.* Holding `&[f32]` into the allocator's pool
   while calling `forward` again (which needs `&mut GraphCache`) is a compile
   error, so the loop shape *requires* ownership at the boundary.
3. *One copy is the minimum anyway.* The data must leave the pool before the
   next execute. `copy_to_cpu` produces the owned `Vec` at exactly
   `n_out × nv` size; R3-A2 removed the second, slice-`to_vec` copy that a
   non-shrunk logits buffer would have needed. After that, every handoff
   (prefill binding → decode binding → sampler borrow → next forward's move)
   transfers 8 bytes of pointer/len/cap, never the 608 KB payload. The recorded
   alternative, copying 607 KB/token at ~300 tok/s, is ~180 MB/s of pure memcpy
   inserted into the engine's most memory-sensitive loop.

### 3.4 Pitfalls & invariants

- **Positions must satisfy `positions[i] < n_ctx`, always.** The preflight
  assert (`graph.rs:`) and the store kernel's hard error
  (`cpu_backend.rs:`, doc 07) both enforce it, because a bad position is an
  out-of-bounds write into a persistent region. The CLI satisfies it
  structurally: positions are `0..nt` and `ctx ≥ nt` by the `max` clamp.
- **`n_ctx` is a run-level constant.** Passing a different `n_ctx` to decode
  than to prefill breaks the run (§2.5, Q3): either silently (regions sized
  on first use) or loudly (the preflight assert). That is why the comment says
  "computed ONCE", and why the decode call (`src/engine/generate.rs:384`)
  closes over the *same* `ctx` binding rather than recomputing it.
- **The legacy `kv_cache` argument is gone (#252).** It was dead on this path
  from the start, because nothing read it in `forward_batch`. [#252] deleted it,
  along with the `KVCache` type and the `crates/minfer-cli/src/main.rs`
  construction, once the storage had already gone in [#244]. `forward_batch`'s
  signature never took it; its `&mut GraphCache` argument is the graph *reuse*
  cache, not a KV binding.

[#244]: https://github.com/yusiwen/minfer/issues/244
[#252]: https://github.com/yusiwen/minfer/issues/252
- **The prefill timer includes one-time setup.** Comparing `Prefill:` lines
  across runs of different prompt lengths (or across builds with different
  fusion env toggles) mixes steady-state prefill cost with build and
  first-submit cost. For steady-state numbers use `minfer bench` (warmup + reps,
  `crates/minfer-cli/src/bench.rs:308`), not the CLI's single-shot print.
- **`n_out` is part of the reuse identity.** Changing it rebuilds the graph
  because it changes the tail topology. The CLI never does that mid-run; the
  server could, and the params comparison handles it (`params_match`, doc 07
  §2.8). But a caller that flips `n_out` per step would rebuild per step.
- **Prefill and decode graphs are two graphs, one cache.** The transition
  costs exactly one rebuild (the first decode step); the KV regions and the
  allocator survive it (doc 07 §2.5). If decode's first step ever seems to
  "lose" prefill's cache, the bug is in region identity (layer index, backend,
  dtype), not in the params scheme, which is what the
  `allocator_survives_rebuild` test pins (doc 07 §4).

## 4. Observe & verify

- **The three printed calibers** — any run prints `Prefill: … tok/s`,
  `Generated: … tok/s`, `Total: … tok/s` (§3.2). On 0.5B CPU expect prefill
  in the thousands of tok/s and decode in the hundreds: the compute-bound vs
  memory-bound split of §2.3, visible in two numbers.
- **`MINFER_TIMING=1`** — decomposes the decode side one level further
  (`src/engine/generate.rs:345-347` times the sampler call, `:388-391` the
  `forward` call; the speculative round loop accumulates forward time at
  `:259-261`, "CPU encode + GPU exec + logits download" per the comment). The
  engine returns the totals in `GenerateOutcome::timing`, and the CLI prints one
  line (`crates/minfer-cli/src/main.rs:1696-1700`), e.g. `[MINFER_TIMING] over 512 tokens:
  sample 0.02 ms/tok (1.2%), forward 3.30 ms/tok (98.8%)`. One
  paragraph is all it needs: it exists to answer "is my decode time
  *inference* or *sampling/streaming*?" On every model in the support matrix
  the answer is overwhelmingly forward, which is why the kernel docs (10/14/15)
  own the optimization story.
- **`MINFER_TRACE=/tmp/t.json`** — the trace records a `prefill` phase
  (opened by `begin_phase`, §3.2) with one step per execute. The step carries
  per-node buffer stats for all 443 nodes and the prefill logits' top-5
  (`attach_step`). Load at `viz/index.html` or `minfer viz`.
- **`MINFER_GRAPH_DUMP=/tmp/d`** — writes `logits_prefill_<NNNNN>.f32` (a process-wide dump counter)
  (`n_out × n_vocab` little-endian f32 values, the exact `Vec` this doc is about) plus
  per-node and per-layer KV dumps (`graph.rs:`), so CPU-vs-GPU logits
  comparisons start from this stage's output.
- **`--dump-graph / --dump-graph-json`** — rebuilds and exports the prefill
  graph (the same `GraphParams` the runtime used, doc 05 §4): the `n_out`
  tail rows are visible as the two `get_rows` nodes before the last FFN, and
  the node count differs from the decode graph's (443 vs 440 on 0.5B).
- **`minfer bench`** — the measurement-grade version of the calibers:
  `pp<P>` (prefill-only) and `tg<T>` (prefill untimed + decode timed) rows
  with llama-bench-style mean/stdev over reps (`bench.rs:`, greedy sampling
  for reproducibility). Use it instead of single-shot prints for any number you
  intend to compare.
- **Tests** — `graph_logits_match_forward_real_model` (graph path vs the old
  imperative path, the acceptance bar for this whole pipeline),
  `tail_reduction_matches_full_nt` (the `n_out` mechanism of §2.4: reduced
  and full-logits graphs agree on the tail rows), and the reuse quartet in
  `graph/cache.rs` (params-only identity), all cited with locations in
  doc 05 §4.

## 5. Cross-references

- [01 — CLI args and model resolution](01-cli-args-model-resolution.md)
  §2.4 — the `--n-ctx` side of the double clamp and the 288 KB/token
  Qwen3-4B arithmetic quoted in §2.5.
- [03 — Model dispatch and weights](03-model-dispatch-weights.md) — how weights got registered under
  the names the graph references.
- [04 — Tokenizer and chat template](04-tokenizer-template.md) — produces
  the `input_ids` this stage feeds in.
- [05 — Graph build (IR)](05-graph-builder-ir.md) — the topology this stage
  triggers: §2.6 prefill-vs-decode classes, §2.7 topology = f(GraphParams),
  §2.8 the `n_out` tail rows.
- [06 — Backend assignment and fusion](06-assign-fusion.md) and
  [07 — Allocator, liveness, KV regions](07-allocator-liveness-kv.md) — the
  two middle steps `forward_batch` runs on a cache miss; §2.5 of 07 is the
  KV-region sizing this doc's `ctx` controls.
- [08 — The scheduler: splits, copies, execution](08-scheduler-execute.md) —
  the `execute` call inside `forward_batch`, and the sync guarantee that
  makes the immediately-following `copy_to_cpu` safe.
- [10 — CPU matmul kernels](10-cpu-matmul-kernels.md) — inside the
  compute-bound side: quantized weight × Q8_0 activations, the GEMM shape
  that makes batching profitable.
- [11 — Attention + vec ops + KV](11-attention-vecops-kv.md) — the consumers
  of the `positions` input: causal masking, RoPE angles, KV store/load.
- [12 — Sampler](12-sampler.md) — the first reader of the returned logits
  Vec; [13 — Decode loop + graph reuse](13-decode-loop-graph-reuse.md) — the
  other caller of `forward`, the rebuild at `nt` 512→1, and the logits-move
  continuation of §2.6.
- [14 — Metal backend](14-metal-backend.md) / [15 — CUDA backend](15-cuda-backend.md) —
  the GPU inside the same call; 15's int8 MMQ prefill is the compute-bound
  argument taken to its kernel-level conclusion.
- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) §3 (pipeline + "timing is
  dual-caliber"), §4.7 (prefill vs decode table) — the compressed version of
  this stage; [`docs/PERF-QWEN3-4B-VS-LLAMACPP.md`](../PERF-QWEN3-4B-VS-LLAMACPP.md)
  §2 — the `n_ctx` over-allocation measurement behind the `ctx` comment in
  `src/engine/generate.rs`.

← [08 — The scheduler: splits, copies, execution](08-scheduler-execute.md) · [Index](./index.md) · [10 — CPU matmul: quantized weights × Q8_0 activations](10-cpu-matmul-kernels.md) →
