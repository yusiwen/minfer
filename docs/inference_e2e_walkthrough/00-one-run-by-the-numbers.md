# 00 · One run by the numbers

> **Scope**: the same run the other fifteen chapters take apart, done once on a model small enough to
> check with a pen: three tokens in, one token out. Read this first if the shapes in the stage
> chapters are still abstract; read it again afterwards to see the whole path in one place.
> Lines verified at `2a281aa` (2026-12-09): this chapter quotes no `src/` line numbers, so the
> pin only names the tree the toy's shape sheet was written against.

The fifteen chapters each take one stage and show its real code and its real numbers
(`n_embd = 896`, 14 query heads of 64, 24 layers, a 151,936-token vocabulary). Those numbers are the
truth about minfer, and none of them can be multiplied by hand. This chapter is the opposite trade:
a toy model with eight dimensions, whose every step fits on a page, run through the *same* stages in
the same order. The toy is a definition, not a model minfer loads — wherever a figure shows a toy
number, it shows the real one beside it, and §12 lists what the toy leaves out.

## 1. The toy model

| item | toy | real (Qwen2.5-0.5B) |
|---|---|---|
| prompt | `the cat sat` | 3 of `n_ctx` 4,096 positions |
| vocabulary | 8 entries | 151,936 |
| embedding width `d` | 8 | 896 |
| attention | 2 query heads x 4 dims, **1** KV head (GQA, group 2) | 14 query heads x 64, 2 KV heads |
| layers | 1 | 24 |
| FFN | 8 → 16 → 8, SwiGLU | 4,864 |
| positions | 6 | 4,096 |

The eight vocabulary entries, in the byte-encoded form the model actually stores (§2.3 of
[04](04-tokenizer-template.md) explains why a space is written `Ġ`):

| id | stored | reads as |
|---|---|---|
| 0 | `the` | `the` |
| 1 | `Ġcat` | ` cat` |
| 2 | `Ġsat` | ` sat` |
| 3 | `Ġon` | ` on` |
| 4 | `Ġmat` | ` mat` |
| 5 | `Ġa` | ` a` |
| 6 | `Ġdog` | ` dog` |
| 7 | `<|im_end|>` | a special token, matched whole |

Three things the toy keeps from the real model because they change the arithmetic, not just the size:

- **Pre-norm blocks, not post-norm.** A layer is `n = RMSNorm(x); h = x + Attn(n); m = RMSNorm(h);
  out = h + FFN(m)`. The normalisation happens *before* each sub-layer and the residual carries the
  un-normalised stream — this is Qwen2's shape and minfer's graph, and it differs from the widely
  copied textbook diagram, which normalises after.
- **SwiGLU, not ReLU.** The FFN computes `down(silu(gate(x)) * up(x))`: two 8→16 projections whose
  product, not a bare activation, feeds the 16→8 one.
- **No positional embedding.** Nothing is added to the token vector at the embedding step: order
  enters later, by rotating `q` and `k` with an angle that depends on the position (§6). A model that
  *added* a position vector would put order into `x` itself and leave attention position-blind.

## 2. The run on one page

<figure class="book-figure">{{#include ../figures/30-one-run-on-a-page.svg}}</figure>

*Figure 30.1 - the whole path at toy size: three pieces become three ids, one pre-norm layer turns them into three vectors, the output projection gives one score per vocabulary entry, the sampler picks one id, and the next step writes one more KV row and reuses the same graph.*

The rest of this chapter walks that picture from the left. One section per step, each with the
arithmetic written out, and each naming the stage chapter that owns it and the real number it
becomes. Nothing here is measured: every toy number is a choice, and the point is that you can
recompute it.

## 3. Step 0 — text to ids

<figure class="book-figure">{{#include ../figures/30-text-to-ids.svg}}</figure>

*Figure 30.2 - text to ids at toy size: the pre-tokenizer cuts the prompt into three pieces, each piece is rebuilt from characters by the merge loop, and each surviving piece is looked up in the eight-entry vocabulary.*

The prompt `the cat sat` is one string. Four steps turn it into `[0, 1, 2]` — the same four
[04](04-tokenizer-template.md) documents at real size:

1. **Special-token scan.** None of the three pieces is a special token, so nothing is consumed here.
   In a chat run this is where `<|im_start|>` would become one id without ever reaching the merge
   loop.
2. **Pre-tokenize.** The `qwen2` rule glues a leading space to the letters that follow it, so the
   pieces are `the`, `" cat"`, `" sat"`. A digit would be its own piece, which is why `2+2` costs
   four ids in the real model (§2.3 of 04).
3. **Byte-encode.** Printable ASCII maps to itself and a space maps to `Ġ`, so the second piece
   becomes `Ġcat`. This is why the vocabulary stores `Ġcat` and not `" cat"`.
4. **Merge, then look up.** The merge loop rebuilds each piece from single characters using the
   toy's merge table:

```text
piece " cat"   chars   Ġ  c  a  t
               rank 2  (Ġ, c)      -> Ġc a t
               rank 3  (Ġc, a)     -> Ġca t
               rank 4  (Ġca, t)    -> Ġcat        (no pair left: stop)
               lookup  vocab["Ġcat"] = 1
piece "the"    chars   t  h  e
               rank 0  (t, h)      -> th e
               rank 1  (th, e)     -> the         (no pair left: stop)
               lookup  vocab["the"] = 0
piece " sat"   the same three merges as " cat", with (Ġ, s), (Ġs, a), (Ġsa, t) at ranks 5, 6, 7
               lookup  vocab["Ġsat"] = 2
```

The output is `id_tokens = [0, 1, 2]`. The real model runs the identical four steps; only the table
is bigger — 151,936 entries and the merge ranks that came out of training — and the merge loop is
the excerpt in [04](04-tokenizer-template.md) §3.2.3.

## 4. The weights, before any math

Every matmul in §7 multiplies a vector by a *weight row*, and the engine never stores that row as
eight f32 numbers. It stores one small scale for a block of values and then integers. The toy's block
is eight values so the arithmetic fits on a line; the real block is 32.

<figure class="book-figure">{{#include ../figures/30-quantized-weights.svg}}</figure>

*Figure 30.3 - the weight row and the activation row quantized: one scale per row, an integer per value, the stored bytes, and the integer dot that scales back to the same answer the f32 rows give.*

Read the figure as three steps:

1. **One scale for the row.** `d = 0.5` is the row's largest magnitude divided by 7, so the largest
   offset lands at `±7` and the stored code is `q = x / d + 8`, an integer in `0..15`.
2. **Four bits per value, two bytes for the scale.** The toy row costs `2 + 4 = 6` bytes for 8
   values, six bits per weight. The real `Q4_0` block is 32 values, `2 + 16 = 18` bytes, **4.5 bits
   per weight** — the real ratio is better because the scale is amortised over four times as many
   values.
3. **The activation side is quantized too**, on the fly, to Q8_0: a scale and 32 int8 values per
   block (`d_a = 0.25`, `q_a = 4 0 4 0 8 2 0 6` here). The kernel's inner loop is then an integer
   dot product, `sum (q - 8) * q_a`, and the two scales are applied once at the end:
   `6 * 0.5 * 0.25 = 0.75`, which is exactly what the f32 rows multiply to.

The toy's numbers were chosen as multiples of their scales, so its round trip is lossless. The real
one is not, and that loss is the trade the format makes: four bits per weight against a small
rounding error. The storage layout, the kernel and the scale arithmetic are in
[10](10-cpu-matmul-kernels.md); the struct is `block.rs`'s `BlockQ4_0` and the dot is
`dot_q4_0_q8_0`.

## 5. One layer is a node list

The math above is what the engine *executes*, but not what it *builds*. The builder emits a list of
nodes — one per operation, each with an output shape — and the scheduler then assigns each node a
backend and cuts the list into runs. At toy size the list is twelve nodes and the whole run is a
single split on the CPU; at real size it is the same list 24 times over.

<figure class="book-figure">{{#include ../figures/30-one-layer-as-nodes.svg}}</figure>

*Figure 30.4 - one pre-norm layer as the builder emits it: twelve nodes from the first norm to the final residual, each with the toy shape it produces.*

Three things about that list are worth noticing, because they are decisions the series explains
later and not implementation detail:

- **The residual, not the normalised stream, is what flows forward.** `add(x, attn)` and
  `add(h, ffn)` take the *un*-normalised input; that is what "pre-norm" means, and it is why the
  norms appear twice as nodes rather than once as a formula.
- **The topology depends only on the parameters**, not on the data: the same twelve nodes are built
  for three tokens and for three hundred. That is what lets the graph be reused across decode steps
  ([13](13-decode-loop-graph-reuse.md)).
- **Nothing in the list says "CPU".** Backend assignment is a separate pass over the same list
  ([08](08-scheduler-execute.md)); at toy size every node lands on the CPU, so the list is one split.

## 6. RoPE: the angle comes from the position

The layer's third node is `rope(q, k)`, and it is the only place where the *order* of the tokens
enters the arithmetic. The idea is small: pair up the dimensions of a head (`0` with `1`, `2` with
`3`) and rotate each pair by an angle proportional to the token's position. The toy uses two pairs
per head, turning `90°` and `45°` per position — a definition, since a real model draws its angles
from a base (10000) over 64 dimensions, and any frequency choice makes RoPE what it is.

<figure class="book-figure">{{#include ../figures/30-rope.svg}}</figure>

*Figure 30.5 - RoPE at toy size: the angle each pair of dimensions turns by at each position, the query of head 0 before and after, and the score that changes because of it.*

Read the last line of the figure as the point of the whole mechanism: **before** the rotation,
position 1's score against position 0 was `0.00`; **after** it, `-2.00`. The score is no longer a
function of the two token vectors alone — it also depends on *where* they sat. That is what lets a
transformer tell `the cat sat` from `sat cat the` inside the attention product; the causal mask only
smuggles in a weaker version of the same information.

Two things the toy makes visible, and one it hides:

- **`q` and `k` are rotated, `v` is not.** The rotation moves information between dimensions, and the
  weighted sum must keep the *values* untouched — §8 shows the consequence in the two KV regions.
- **The rotation is a function of the position only**, so a token's rotated key depends on nothing
  else; the score between positions `i` and `j` therefore depends on both positions, which is how a
  relative signal appears without anyone computing a relative distance.
- **Hidden:** in the toy the tokens' signals occupy *disjoint* dimensions (each embedding is a
  one-hot pair), so a rotation can never make two different tokens overlap: position 2's
  off-diagonal scores stay `0.00` while position 1's move. In the real model every one of the 64
  dimensions is shared, and the score becomes a function of the position *difference*.

## 7. Attention: nine scores, one mask

After the rotation, the projections give the rotated `q` and `k` (and the unrotated `v`):

```text
n1      = [2 0 0 0 2 0 0 0]   [0 2 0 0 0 2 0 0]   [0 0 2 0 0 0 2 0]
q rope  = [2 0 0 0 1 0 0 0]   [-2 0 0 0 -1 0 0 0]  [0 0 0 2 0 0 0 1]
k rope  = [2 0 0 0]           [-2 0 0 0]           [0 0 0 2]      (v stays [2 0 0 0] [0 2 0 0] [0 0 2 0])
```

<figure class="book-figure">{{#include ../figures/30-attention.svg}}</figure>

*Figure 30.6 - attention at toy size after the rotation: nine scores for one head, the causal mask, the softmax weights per row, and position 2's output as a weighted sum of the value rows.*

Three things happen between those vectors and the output:

1. **Scores, scaled.** `s_ij = q_i . k_j / sqrt(hd)` with `hd = 4`, so the divisor is 2 and the diagonal
   scores are `2.0`. Position 1 against position 0 is `-2.0`, because the rotation has turned its query
   away from the earlier key; that single number is RoPE's contribution to this matrix.
2. **The mask.** Position 0 may look only at 0, position 1 at 0 and 1, position 2 at all three. The
   blocked cells are `-inf` before the softmax, which is what makes them probability zero — a mask
   applied *after* the softmax would have to renormalise.
3. **The weighted sum.** Position 2's weights are `0.107 / 0.107 / 0.787`, so its output is
   `0.107 · v0 + 0.107 · v1 + 0.787 · v2 = [0.213, 0.213, 1.574, 0]`. Position 1's weights are
   `0.018 / 0.982` — after RoPE it is nearly self-attending, because its key and its own query still
   point the same way. Head 1 runs the same `k`/`v` with `q` halved and weights
   `0.212 / 0.212 / 0.576` at position 2, the two heads genuinely disagreeing about how much history
   to use.

The two 4-wide head outputs concatenate to 8, the toy's `W_O` averages each dimension with its
counterpart (so both halves carry both heads), and the result is added to the un-normalised input:

```text
attention out = [2 0 0 0 2 0 0 0]   [0.137 1.863 0 0 0.137 1.863 0 0]   [0.318 0.318 1.363 0 0.318 0.318 1.363 0]
h = x + out   = [3 0 0 0 3 0 0 0]   [0.137 2.863 0 0 0.137 2.863 0 0]   [0.318 0.318 2.363 0 0.318 0.318 2.363 0]
n2            = [2 0 0 0 2 0 0 0]   [0.096 1.998 0 0 0.096 1.998 0 0]   [0.265 0.265 1.965 0 0.265 0.265 1.965 0]
```

`n2` is what the FFN consumes in §9. The real model runs this nine-score computation 14 times per
layer — once per query head, over 64 dimensions each, with 2 KV heads shared 7 ways.

## 8. The KV rows: the position is data

Attention needs the rotated `k` and the plain `v` of every earlier position, and those are what the
two persistent regions hold. At toy size each region is `[6][4]` — six positions, four dimensions —
and the first three rows are what the prefill wrote:

<figure class="book-figure">{{#include ../figures/30-kv-rows.svg}}</figure>

*Figure 30.7 - the two KV regions of the toy layer: the K region holds the rotated keys and the V region the unrotated values, the prefill filled rows 0-2, the first decode step writes row 3 at the position the graph carries, and attention reads the contiguous range 0 ..= 3.*

The K and V rows for the same position are different vectors, and the difference is exactly §6's
rotation: position 1's key is `[-2, 0, 0, 0]` while its value is `[0, 2, 0, 0]`. A reader who skips
RoPE would expect the two regions to hold the same numbers in a different order; they do not.

The decode step that follows the prefill appends the token the sampler chose — say id 3, `on`. Its
embedding is `[0,0,0,1,0,0,0,1]`, its norm is `[0,0,0,2,0,0,0,2]`, and its key is that norm's first
four dimensions *rotated by position 3*: `[0, 0, -1.414, -1.414]`. One row written, no data moved.

Three consequences, and they are the reason this chapter spends a section on four columns of numbers:

- **The row index is the position**, and the position is a value the graph carries, not a shape. That
  is why the same graph can serve a one-token decode after a 300-token prefill
  ([13](13-decode-loop-graph-reuse.md) is the whole argument).
- **The read window is contiguous**: `0 ..= pos`. Nothing has to be gathered or compacted.
- **The width is the GQA ratio.** Four floats per row here because both query heads share one KV
  head; the real model caches `n_kv_embd = 128` floats per position per region, 24 KB for K and V
  across 24 layers at f32 ([11](11-attention-vecops-kv.md) does that arithmetic).

## 9. The FFN, then one score per word

`n2` is what the second half of the layer consumes. The toy's FFN is the real shape at quarter size:
two projections from 8 to 16, a SiLU gate multiplied by the up projection, and one projection back to
8 — then the residual, the final norm and the output projection.

<figure class="book-figure">{{#include ../figures/30-ffn-and-logits.svg}}</figure>

*Figure 30.8 - the FFN and the output projection at toy size: the two 8-to-16 projections, the SwiGLU product, the projection back to 8, the residual, the final norm, and the eight scores that end in a prediction.*

Three things to read off it:

- **Only four of the sixteen hidden units are non-zero**, because the toy's `W_gate` and `W_up` read
  four dimension pairs and zero the rest. That is a legibility choice, not a property of SwiGLU: the
  real FFN is 4,864 wide and every unit participates.
- **The gate is what makes SwiGLU a gate.** `silu(gate) * up` — the same input, projected twice and
  multiplied, so one half decides how much of the other half passes. A bare `ReLU` FFN (the textbook
  version) would be one projection, an activation, one projection.
- **The output projection is the vocabulary.** `logits = n2f . W_lm` gives one score per entry; the
  largest is id 3, `on`. That is the whole of what the engine means by "predicting the next token":
  a score per vocabulary entry, not a word.

The three rows the toy produces for one run, in the shape the code prints them, are the reason the
chapter spends a section on each stage at all: every one of them is a step of the same eight numbers.

## 10. The sampler, then the loop

The last position's eight logits go through the sampler's gates and come out as one id. At toy size
the chain is short enough to show every step:

<figure class="book-figure">{{#include ../figures/30-sampler-and-loop.svg}}</figure>

*Figure 30.9 - the sampler and the loop at toy size: softmax over the eight scores, top-k keeping three, the greedy pick, and three decode steps that reuse one graph and write one KV row each.*

- **Softmax** turns the scores into probabilities; the largest is 0.848 for `on`.
- **Top-k** keeps three of the eight and drops the rest — at real size it keeps 40 of 151,936.
- **Greedy** takes the largest; with a temperature above zero the kept three are renormalised and one
  is drawn instead. The toy's story only works with greedy or a fixed seed, which is why
  [12](12-sampler.md) treats the draw as the one non-deterministic step.
- **The loop** repeats the whole chapter three times, one KV row per step, and stops when the
  configured token count is reached: `the cat sat on the mat`. The first decode step is also the one
  place a run rebuilds the graph (three tokens to one); after that the same graph serves every step
  ([13](13-decode-loop-graph-reuse.md)).

## 11. The shape sheet

What each later step produces, at toy size. The next sections fill in the numbers; this table is the
contract they have to satisfy.

| step | what it does | toy shape | real shape | stage chapter |
|---|---|---|---|---|
| 1 | embedding lookup: one row per id | `[3][8]` | `[3][896]` | 11 |
| 2 | `RMSNorm`, then Q, K, V projections | `Q [3][8]`, `K/V [3][4]` | `Q [3][896]`, `K/V [3][128]` | 11 |
| 3 | RoPE on q and k, then the KV write | `q,k` rotated in place | same buffers | 11 |
| 4 | causal attention over positions `0..=pos` | scores `[3][3]`, out `[3][8]` | scores `[3][3]` per head | 11 |
| 5 | `W_O`, residual, `RMSNorm`, SwiGLU FFN, residual | `[3][8]` | `[3][896]` | 10, 11 |
| 6 | output norm and the vocabulary projection | logits `[3][8]` | logits `[3][151936]` | 11 |
| 7 | sampler: top-k, softmax, one draw | 8 logits → 1 id | 151,936 → 1 id | 12 |
| 8 | decode: one new row, same graph | KV `[4][4]` per region | KV `[4096][128]` per region | 07, 09, 13 |

Two rows of that table are about the toy's *smallest* real difference from the textbook: Q is 8 wide
because there are 2 heads of 4, but K and V are only 4 wide because there is **one** KV head shared
by both query heads. minfer's cache arithmetic is built on that ratio — the real model has
`n_kv_embd = 128` against `n_embd = 896`, 7x narrower — and the toy keeps the same relation at 2x.

## 12. What the toy hides

| the toy | the real engine | where |
|---|---|---|
| a block holds 8 values: 6 bytes, 6 bits per weight | a Q4_0 block holds 32: 18 bytes, 4.5 bits per weight | 10 |
| two angle steps, 90 and 45 degrees per position | a base-10000 ladder over 64 dimensions, so each pair turns far less | 11 |
| one layer, run once | 24 layers, 28 matmuls each | 10, 11 |
| the arithmetic, written out | the same math as graph nodes, built once and reused | 05-08 |
| K/V rows written at `pos` | two persistent KV regions per layer, positions as data | 07, 09 |
| 8 f32 logits in a table | 151,936 logits, 607 KB of f32, plus the sampler's whole gate chain | 12 |
| one rebuild, one run | graph reuse keyed on `GraphParams`, one rebuild per run | 13 |
| CPU, scalar, one thread | SIMD dots, a thread pool, Metal and CUDA backends | 10, 14, 15 |

The chapter is not a substitute for those: it is the map you can keep in your head while you read
them.

## 13. Where this chapter sits

- It is not a stage: the fifteen numbered chapters are the stages, and this one runs all of them at
  once on data small enough to check.
- It reads in one pass (about fifteen minutes) before chapter 01; come back to it after 13 to see
  why the decode loop is the shape it is.
- Every claim about the real model is the stage chapter's; every number here is the toy's own
  definition, and §11 is the table that keeps the two apart.

← [Index](./index.md) · [01 — CLI args and model resolution](01-cli-args-model-resolution.md) →
