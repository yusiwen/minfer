# Formulas — every equation the docs use, stated once, with the document that owns it

This is the arithmetic spine of the corpus: one entry per equation, the document
and section that derives or states it, and one line on what the equation decides.
It exists because the equations arrive in build order — RoPE in the walkthrough's
attention stage, the Q8_0 scale in a matmul doc, the KV row width in the CUDA
tutorial — which is the wrong order for looking one up.

**Boundary with the [Glossary](GLOSSARY.md).** The glossary is vocabulary for the
CUDA campaign corpus: terms, coinages, and the campaign's own ratios, one line
each, classified into seven layers. This page is formulas for the whole `docs/`
tree, written so they can be computed from: symbols, the relation, and the owner.
When a formula and a glossary term are the same idea, the glossary has the name
and this page has the equation.

**There is no MathJax in this book, on purpose.** Every formula below is an inline
code span — `scale = 1/√hd` rather than a typeset fraction — because a book whose
figures are build-time SVG and whose site loads nothing remote must also survive a
reader with no JavaScript. The cost is notation; the benefit is that a formula
renders in a diff, in a terminal, and in the print route.

## How to read this page

- **Symbols are the docs' own** and they are not perfectly consistent across
  documents: `hd`, `n_embd_head` and `d` all appear for the head dimension;
  `n_head_kv` and `nk` both appear for the KV-head count. The name each document
  uses is the name in its row.
- **`Owner`** is where the equation is stated or derived, as `document · section`.
  Code is cited as `` `path::symbol` `` and never by line number.
- **A row is a claim that the document contains that relation.** Where a document
  states it in words and the row gives the algebra, the row says *stated in words*.

## L1 — What the model computes

| Formula | What it decides | Owner |
|---|---|---|
| `n_embd = n_head · hd` | The head split: Qwen2.5-0.5B is 14 heads × 64 = 896. Every shape downstream is this product or a slice of it. | walkthrough 11 · §2.1; `ARCHITECTURE.md` §8 |
| `scale = 1/√hd` | The QK scale. Qwen3's decoupled head (`hd = 128`, not `n_embd/n_head`) changes the number, not the form. | walkthrough 11 · §2.1; `QWEN2-SUPPORT.md` §1 (`1/√n_embd_head` via `HParams::attention_scale()`); `QWEN3-SUPPORT-PLAN.md` §2.1 |
| `score[t][s] = q_t · k_s × scale`, for `s ≤ t` | Which earlier tokens a query looks at, and how strongly. The `s > t` half is the causal mask: forbidden, not small. | walkthrough 11 · §2.1 |
| `weight[t][·] = softmax(score[t][·])` | Turns scores into a distribution over the prefix. | walkthrough 11 · §2.1 |
| `out_t = Σ_s weight[t][s] · v_s` | The head's output: a weighted mix of the cached values. | walkthrough 11 · §2.1 |
| `hk = h / (n_head / n_head_kv)` | Which KV head a query head reads. Integer division, because the mapping is grouped: 14 queries over 2 KV heads is 7 each. | walkthrough 11 · §2.4 |
| `nkt = n_head_kv · hd` | The KV row width — the quantity every cache sizing calculation starts from. | `cuda_tutorial/05-kernels-attention-host.md` · §4 |
| `freq_i = 1 / base^(2i/hd)`, subspace `i` of `hd/2` | RoPE angular speed per subspace: low subspaces rotate fast and carry local position, high ones rotate slowly. | walkthrough 11 · §2.3 |
| rotate the pair `(2i, 2i+1)` by `pos · freq_i` | Position enters as a rotation, so the query-key dot product depends on `m − n` only. | walkthrough 11 · §2.3 (*stated in words*) |
| `y = x / sqrt(mean(x²) + eps) × weight` | RMSNorm: rescale to unit RMS, then apply the learned gain. No mean subtraction — that is the whole difference from LayerNorm. | walkthrough 11 · §3.2.1 (`src/vec_ops/rms_norm.rs`) |
| `silu(x) = x / (1 + e^(−x))` | The activation. One exponential per element, which is why its fused kernel is measured separately from ReLU's. | `GLOSSARY.md` · L1; `CUDA-TECH-PRIMER.md` §6.2 (kernel inventory) |
| `h = silu(W_gate x) ⊙ (W_up x)`, `y = W_down h` | The gated FFN. The elementwise product between two matmuls is the fusion seam the decode path exploits. | `GLOSSARY.md` · L1 (*stated in words*) |
| `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)` | Logits to a probability distribution; the sampler's first arithmetic step. | walkthrough 12 · §2.2 |
| `softmax` with `exp(x − max)` | The same distribution, computed so that `exp` of a logit in the tens cannot overflow `f32`; `vec_soft_max_f32` writes exactly this and returns the sum. | `cuda_tutorial/05-kernels-attention-host.md` · §2.1; `ARCHITECTURE-ROADMAP.md` §4 |
| `m_new = max(m_old, chunk max)`, `l_new = l_old · exp(m_old − m_new) + Σ exp(s − m_new)`, `o` rescaled by the same factor | Online softmax: one scalar correction per chunk, so the score row never has to exist in full. The prefill attention kernel's inner loop. | `cuda_tutorial/05-kernels-attention-host.md` · §2.2 |

## L1 — Scores to an id

| Formula | What it decides | Owner |
|---|---|---|
| `logits[t] -= count(t) · frequency_penalty`; `logits[t] -= presence_penalty`; then `logits[t] = logits[t] ≤ 0 ? logits[t] · repeat_penalty : logits[t] / repeat_penalty` | The three penalties in one pass over the last 64 tokens (`repeat_last_n`), matching `llama_sampler_init_penalties` semantics. Both branches of the repeat penalty push the token down; one pass, three ideas. | walkthrough 12 · §2.4 (`src/sampler.rs::apply_penalties`) |
| top-k: keep the `k` highest logits, mask the rest to `−∞` (default `k = 40`) | A fixed-size lid on the tail: always 40 candidates, certain or not. | walkthrough 12 · §2.5 |
| top-p: keep the smallest set whose probabilities sum to at least `p` (default `0.95`) | An adaptive cut: the surviving set is a property of the distribution, not of the configuration. | walkthrough 12 · §2.5 |
| `z_i / temperature`, then softmax, then draw (default `0.8`) | The last stage: it weights the survivors, it does not select them. | walkthrough 12 · §2.6; `USAGE.md` (`--temp`) |
| pipeline order: logit bias → penalties → top-k → typical → top-p → min-p → XTC → temperature, with mirostat as the alternative path | Order is part of the semantics: swapping two stages changes the output distribution, so the order is a contract, not a convenience. | `GRAMMAR-DESIGN.md` §5; `USAGE.md` §"Sampler pipeline and invariants" |

## L2 — Numerics and data formats

| Formula | What it decides | Owner |
|---|---|---|
| `amax = max abs(x)`, `d = amax / 127`, `q_i = round(x_i * (1/d))`, 34 bytes per 32 values | The Q8_0 activation block, computed per row on the fly: 2 bytes of `f16` scale plus 32 signed bytes. Rounding is round-to-nearest-even; scalar, AVX2 and the CUDA device quantizer all compute `id = 1/d` (not the algebraically equal `127/amax`, which can flip a tie by one ULP, #1033) so all three store the same bytes. | walkthrough 10 · (the quantize block, `src/quants/avx2.rs::quantize_avx2`); `CUDA-BACKEND-DESIGN.md` §4.7 |
| a Q4_0 block is 32 values in 18 bytes = 4.5 bits per weight | Why a 7B model is about 4 GB rather than 14: the block, not the dtype, sets the file. | walkthrough 02 · §2.3 "Quantized sizing: 32 values in 18 bytes"; walkthrough 00 · §12 |
| `bytes per row = elements / elements_per_block × bytes_per_block` | Row addressing for a quantized tensor — and the reason a width that is not a whole number of blocks is a refusal. | `GGUF-TOOLING.md` §1.5 |
| `size = Σ ggml_pad(nbytes(t_i), alignment)`, and `info[i].offset = Σ_{j<i} ggml_pad(nbytes(t_j), alignment)` | The GGUF data section and every tensor offset in it. Padding is per tensor, in tensor order. | `GGUF-TOOLING.md` §1.4 |
| `offset = pos · nkt` per region | How a KV position maps to bytes: no indirection, which is why "positions are data" keeps the graph topology fixed. | `BUG-6-KV-CACHE-INDEXING.md` §"Expected KV Cache Layout" |
| parity: greedy output identical, or within `0.05` of a CPU `f64` reference | What "correct" means for a kernel before any speed number counts. Bitwise where the contract says so, a named tolerance otherwise. | `GLOSSARY.md` · L7; `GATE-CONTRACT.md` |

## L3 — The performance model

| Formula | What it decides | Owner |
|---|---|---|
| `ceiling = min(peak FLOP/s, AI × peak bandwidth)`, `AI = FLOPs / bytes moved` | Whether a kernel is bound by arithmetic or by bytes. The roofline, in one line. | `GLOSSARY.md` · L3; `CUDA-TECH-PRIMER.md` §5 |
| GEMV in `f32`: `2 FLOP / 4 bytes = 0.5 FLOP/byte` | A decode GEMV cannot be made compute-bound by better code — only by moving fewer bytes (quantize) or reusing them (more tokens). | `cuda_tutorial/04-kernels-matmul.md` · §3.1 |
| quantized decode: about `1 MAC per weight byte` | The intensity that puts every decode kernel far below a GPU's ridge: the campaign's premise. | `GLOSSARY.md` · L3 |
| `tok/s ≤ bandwidth / bytes-per-token` | The decode ceiling a measurement is checked against, with `bytes-per-token = weights + KV read/write + logits`. | walkthrough 15 · §2.2; `GLOSSARY.md` · L3 |
| `bytes per token per layer = 2 · nkt · bytes per element` (K and V) | KV traffic. Qwen2.5-0.5B: `nkt = 2·64 = 128`, so 1 KB per token per layer at `f32` and 512 B at `f16`, model-wide ×24 layers. | `cuda_tutorial/05-kernels-attention-host.md` · §4 |
| batching `nt` tokens multiplies the MACs and leaves the weight traffic alone | Amortization: the only lever that moves intensity without touching the format. | `GLOSSARY.md` · L3 |

## L4 — Micro-architecture

| Formula | What it decides | Owner |
|---|---|---|
| `blocks = ceil(N / threads_per_block)`, `warps = threads_per_block / 32`, `threads_per_block ≤ 1024` | The launch geometry, decided before the kernel body. Warp = 32 threads; a block that can co-reside is the unit of shared memory. | `cuda_tutorial/01-gpu-mental-model.md` · §2.1; `cuda_tutorial/02-minimal-cuda.md` |
| `acc += Σ_{i=0..3} q_i · q'_i` per instruction | The 4-way int8 dot (`dp4a` on NVIDIA, `SDOT` on ARM): the integer path the decode MMVQ family is built from. | `CUDA-TECH-PRIMER.md` §6.2 (kernel inventory) |
| `C[nt][od] = A[nt][id] · B[od][id]ᵀ` | The prefill GEMM, stated in the doc as the shape the tiling is organised around. | `cuda_tutorial/04-kernels-matmul.md` · §2.3 |
| weight traffic `≈ weight bytes × nt / tile_tokens` | The reuse arithmetic: without tiling each weight byte is read `nt` times; with a 64-token tile, `nt/64` times. At `nt = 1` (decode) the ratio is 1 and tiling buys nothing. | `cuda_tutorial/04-kernels-matmul.md` · §2.3 |

## L5 — Speculation

| Formula | What it decides | Owner |
|---|---|---|
| draft `d` tokens, verify in one forward with `nt = d+1`, `n_out = d+1` | The shape of one round: the draft is `d` sequential decode steps, the verification is one batched prefill-shaped pass. | `SPECULATIVE-DECODING-PLAN.md` §3 |
| `E[a] = Σ_{i=1..d} p^i` | Expected accepted tokens per round under an independent per-position acceptance probability `p`. | `GLOSSARY.md` · L1 |
| win rule: `E[a] · C_T(1) > C_T(d+1) + d · C_D` | Whether a round is worth running at all: expected accepted tokens valued at the target's per-token cost must beat one verify at batch `d+1` plus `d` draft forwards. The whole D5 plan reduces to this inequality. | `GLOSSARY.md` · L1; `cuda_optimization_steps/80-d5-0-cost-model.md` |
| break-even `p*`: the root of `E[a](p) · C_T(1) = C_T(d+1) + d · C_D` | The minimum acceptance rate at which speculation wins, per draft length. The measured values are on the cost-model record, not here. | `GLOSSARY.md` · L3; `cuda_optimization_steps/80-d5-0-cost-model.md` (*stated in words*) |

## L6 — Memory, offload, and the engine boundary

| Formula | What it decides | Owner |
|---|---|---|
| `weights_bytes + pooled + transient ≤ budget`, and every allocation that would break it fails instead | Account before allocating: the length contract lives with the buffer reference, so an allocation either fits the accounting or is refused. | `MEMORY-POLICY-DESIGN.md` §1 (E4) |
| offload fit: `gpu_layers ∈ [0, n_layers]`, blocks `0..gpu_layers` on the device, the rest on the host | A prefix, not a knapsack: the plan is one integer read by the loader, the builder and the assignment pass. | `MEMORY-POLICY-DESIGN.md` §2 (E5); ADR-0015 |
| a failed device-memory query is not a zero budget | Three states — measurement, failed query, no device — and only two of them may set a number. A failed query falls back to weights-only accounting with a note. | ADR-0016 |

## L7 — Measurement

| Formula | What it decides | Owner |
|---|---|---|
| `verdict = median over interleaved matched rounds of the per-round ratio` | Why an A/B on shared hardware is medians of interleaved rounds and never two sequential sums: thermal and co-tenant drift cancel inside the window. | `GATE-CONTRACT.md` §4; `CUDA_OPTIMIZATION.md` §0 (every row is interleaved) |
| a gate is bounded by work, not by wall-clock seconds | What a timeout may be: a round count, so a slow machine slows the gate instead of failing it. | `GATE-CONTRACT.md` §4 |
| the success bar is written into the step doc before the measurement | A threshold chosen after the number is not a threshold. | `GLOSSARY.md` · L7 |

## By document

The reverse direction — what each document contributes to this page. Documents not
listed here carry no equation that is not already owned above.

| Document | Formulas it owns |
|---|---|
| `inference_e2e_walkthrough/11-attention-vecops-kv.md` | head split, QK scale, score, softmax weights, value mix, GQA map, RoPE angles and rotation, RMSNorm |
| `inference_e2e_walkthrough/12-sampler.md` | sampler softmax, the three penalties in one pass, top-k, top-p, temperature |
| `inference_e2e_walkthrough/10-cpu-matmul-kernels.md` | the Q8_0 activation block (`amax/127`, `round`, 34 bytes) |
| `inference_e2e_walkthrough/02-gguf-load.md`, `00-one-run-by-the-numbers.md` | Q4_0 block sizing, 18 bytes per 32 values |
| `inference_e2e_walkthrough/15-cuda-backend.md` | bytes-per-token decomposition behind the decode ceiling |
| `cuda_tutorial/01-gpu-mental-model.md` | warp size, per-block thread limits |
| `cuda_tutorial/04-kernels-matmul.md` | GEMV arithmetic intensity, the tiling trade |
| `cuda_tutorial/05-kernels-attention-host.md` | stable softmax, online softmax, KV bytes per token per layer |
| `GGUF-TOOLING.md` | per-tensor byte layout, data-section size and the offset identity, alignment |
| `QWEN2-SUPPORT.md`, `QWEN3-SUPPORT-PLAN.md` | the attention scale as the model declares it, including the decoupled head |
| `CUDA-BACKEND-DESIGN.md` | the device quantizer's `amax/127` with round-to-nearest-even parity |
| `BUG-6-KV-CACHE-INDEXING.md` | the KV position-to-offset mapping |
| `MEMORY-POLICY-DESIGN.md`, ADR-0015, ADR-0016 | the accounting inequality, the offload prefix, the three budget states |
| `SPECULATIVE-DECODING-PLAN.md`, `cuda_optimization_steps/80-d5-0-cost-model.md` | one round's shape, expected accepts, the win rule and its break-even |
| `CUDA-TECH-PRIMER.md` | the roofline's place in the performance model, the dp4a kernel family |
| `GATE-CONTRACT.md` | medians of interleaved rounds, work-bounded gates |
| `GLOSSARY.md` | the roofline and amortization statements, `E[a]`, the win rule, parity tolerance, the pre-registered bar |

## What this page is not

- **Not a derivation.** The documents derive; this page states. Where the algebra
  matters — the online-softmax correction, the GGUF offset identity — the owner
  column points at the section that does the work.
- **Not a measurements table.** Every number here is a symbol or a unit. The
  measured values live in the campaign records (`cuda_optimization_steps/`), in
  [`TEST-BASELINES.md`](TEST-BASELINES.md), and in
  [`CUDA_OPTIMIZATION.md`](CUDA_OPTIMIZATION.md).
- **Not the glossary.** Terms, coinages and campaign ratios stay in
  [`GLOSSARY.md`](GLOSSARY.md); this page holds only what can be computed.
