# MoE support and the experts map — plan

**Status:** forward plan, recorded 2026-12-10. No code exists for anything below; the
slices are a proposal, not a record of work in flight.
**Home.** The release entry is [`ARCHITECTURE-ROADMAP.md`](./ARCHITECTURE-ROADMAP.md) §6.3
(v0.0.11); the family entry is [`MODEL-SUPPORT-ROADMAP.md`](./MODEL-SUPPORT-ROADMAP.md)
Tier 2 #1; this page is the design and slicing record those two point at.
**Convention.** A slice gets its GitHub issue when the release's scope is confirmed
(roadmap §6.9: the issue set is written first, then the milestone). Until then this page
is the plan of record, and a scope change is a PR to it.

---

## 1. The thing being aimed at

The reference is Basalt's stats page ([basalt.jgulfo.com](https://basalt.jgulfo.com/)),
specifically its **experts panel**: a honeycomb of 640 cells sampled evenly from every
layer of a MoE (Mixture-of-Experts) model. Each cell is one expert, and three encodings
carry the whole state:

| Encoding | Meaning |
|---|---|
| colour | which tier the expert's weights live in *now* — VRAM (video RAM), a peer card, CPU-RAM, the file |
| brightness | how often decode (the per-token generation pass) looked it up lately, decaying |
| edge | a lookup that left the GPUs in the last second |

Above the grid, three percentages give the same split for the last request (the screenshot
this plan was written from reads 96.7 % VRAM / 0.0 % over PCIe / 3.3 % CPU-RAM); below it,
`640 of 10,240 shown` states that the map is a sample, not the population.

**The thesis of this plan.** That panel is a *readout of two machines*, not a chart:

1. an **expert cache** that decides, per expert, whether its weights are resident in VRAM
   or streamed from host memory (through PCIe — Peripheral Component Interconnect
   Express) on demand, and
2. a **router** that decides, per token, which experts to look up at all.

A page that draws the honeycomb without those two machines would be drawing something
else — a heat map of nothing, with every cell the same colour. So the order below is
routing → per-expert addressing → grouped matmul → residency and telemetry → the page.
The map is the *last* slice, and it is only worth building because the slices before it
produce its two axes.

---

## 2. Baseline: what minfer has today

| Capability | Today | Evidence |
|---|---|---|
| Architectures | `qwen2`, `qwen3` dense only; no routed experts anywhere | `models/mod.rs` dispatch |
| Routing shape in the IR | expressible: zero-copy views, `GraphBuilder::split_parts`, `Op::GetRows` | compute-graph design, rule 10 |
| Placement | per **block** (`OffloadPlan { gpu_layers, n_layers }`), a prefix | `graph/offload.rs` |
| Residency notion | none: a weight tensor is one buffer on one backend | `graph/alloc.rs` |
| `/metrics` | Prometheus text: requests, worker, queue, token rates, KV occupancy | `crates/minfer-cli/src/server/metrics.rs` |
| A page on the serving port | none — `/v1/chat/completions`, `/v1/models`, `/health`, `/metrics` only | `crates/minfer-cli/src/server/mod.rs` |
| A development visualizer | `minfer viz`, separate port, embedded `viz/` assets, per-node SSE | `crates/minfer-cli/src/server/viz.rs`, `src/live.rs` |
| F6 tooling | `convert` accepts `Qwen2ForCausalLM` only; the weight encoders are row-based | `crates/minfer-cli/src/convert.rs` |
| GGUF parsing | up to 4 dimensions, so a 3-D expert tensor parses | `gguf.rs` |

Two consequences follow, and both shape the slices:

- **Per-block offload is not per-expert offload.** `gpu_layers` moves a *prefix of
  blocks*; a MoE block holds every one of its experts in the same tensor. The panel's
  colour axis needs a residency answer *per (layer, expert)*, which the loader does not
  produce today. That is the load-bearing change, and it is why A4 exists.
- **The development visualizer is not the product surface.** `minfer viz` streams one
  event per executed graph node with lazy arming; a stats page has to be cheap while
  nobody is looking, must survive `serve`, and must not depend on a browser tab being
  open. The page reuses that *pattern* — embedded assets and server-sent events (SSE) —
  and none of its traffic.

---

## 3. Decisions this plan defers to an ADR

Four choices constrain later work, and each gets an architecture decision record (ADR)
before the slice that needs it.

**D1 — what an expert cache costs in determinism.** *ADR owed at B2.* With every routed
expert computed on one backend, a token is bit-identical across runs and between solo and
batched execution. With a cache, a token whose expert was evicted computes that expert on
the CPU, and the last bits of the logits change — so a greedy answer can fork. Basalt
documents exactly this and accepts it. minfer's gate culture does not accept it *silently*,
so the record must state both halves: the no-cache path stays bit-identical (a gate), and
the cache's gate is **identity of tier assignment** — same plan, same request sequence,
same tokens — not identity with the all-resident run. Writing this after B2 lands is how a
"flaky" gate is born.

**D2 — per-expert addressing.** A 3-D tensor registered as one weight cannot be placed in
pieces, so the loader must expose each `(layer, expert)` slice as its own addressable
weight. The map, the cache and the memory accounting then all read the same handle.

**D3 — aggregate versus sample telemetry.** Prometheus gets counters and gauges
(`minfer_expert_lookups_total{tier="vram"|"ram"|"file"}`); the page gets a sampled JSON
document (`GET /stats/experts`). Ten thousand labelled series per scrape is the thing to
avoid: it turns every `/metrics` poll into a megabyte of text for a number nobody plots.

**D4 — what one cell is.** For a MoE model, one cell per sampled expert, stratified across
layers and deterministic given `(n_layers, n_expert, shown)` so two scrapes are
comparable. For a dense model, one cell per weight block by bytes — which makes the same
widget useful *before* MoE exists, and pairs it with `--gpu-layers` today.

---

## 4. Slices

Sizes are S/M/L/XL as in the roadmap. Every acceptance line is a command or a named gate,
because an acceptance criterion that cannot be turned into one is not a criterion.

### Part A — MoE correctness, all experts resident (v0.0.11)

| # | Slice | Touch points | Acceptance | Size |
|---|---|---|---|---|
| A0 | Design record `docs/MOE-DESIGN.md`: routing, 3-D layout, grouped matmul, KV and memory budget, the D1 determinism contract | docs only | the record exists and §6.3 links it | S |
| A0b | F6 dependency: `convert`/`quantize` for 3-D expert tensors — or an explicit decision to consume llama.cpp's packs and record the provenance | `convert.rs`, `tooling.rs` | a converted pack loads and matches the reference pack's tensors | M |
| A1 | Router + expert FFN as a **composition** (the correctness oracle): `ffn_gate_inp` matmul → top-k → softmax → per-expert views of the three expert tensors → weighted sum | `models/qwen3moe/`, `graph/builder.rs` | greedy tokens match llama.cpp on a one-layer fixture; the report states the node count | M |
| A2 | `Op::MoEFFN` — one grouped matmul node over the selected experts — on **CPU** | `graph/ops.rs`, `graph/cpu_backend.rs`, `kernel.rs` | logits bitwise equal to A1's composition | L |
| A3 | `Op::MoEFFN` on **CUDA** and **Metal** | `graph/cuda_backend.rs`, `graph/metal_backend.rs`, kernel sources | same comparison class as the other fused-vs-composed gates | L |
| A4 | Per-expert weight registration + 3-D GGUF load: each `(layer, expert)` addressable | `models/qwen3moe/loader.rs`, `models/weight_reg.rs`, `gguf.rs` | `minfer info` prints the expert dims; a registration test asserts every expert is addressable | M |
| A5 | Qwen3-MoE (30B-A3B) end to end: chat template, CLI, `serve` | `models/mod.rs`, template set | scripted real-model gate against a pinned llama.cpp reference | M |
| A6 | Batching: solo versus batched identity with every expert resident | `server/batch.rs` | greedy tokens equal on both paths | S |

A1 exists **only** to be the oracle. Composing 128 experts into views works and is honest
about what the intermediate representation (IR) can do, but it puts
`n_expert × n_layers` views in one graph. A2 is checked against that composition, and
nothing ships it.

### Part B — residency and telemetry

| # | Slice | Touch points | Acceptance | Size |
|---|---|---|---|---|
| B1 | `ExpertResidency`: `(layer, expert) → tier + slot`, all-device at first (v0.0.11) | `graph/offload.rs`, new `graph/expert_residency.rs` | a pure unit test over a synthetic plan; no behaviour change | M |
| B2 | **Expert cache + demand streaming** (v0.0.13): budget from E4's accounting, LRU by last-routed step, host→device on the existing async copy path, one wait per copy at first read | `graph/expert_residency.rs`, `graph/allocplan.rs`, `graph/scheduler.rs` | tier histogram equals the plan; D1's identity gate; a measured tokens/s at a stated offload share | L |
| B3 | Telemetry: `minfer_expert_lookups_total{tier}`, `minfer_experts_resident{tier}`, and `GET /stats/experts` | `crates/minfer-cli/src/server/metrics.rs`, `.../server/mod.rs` | a served-JSON test asserts the shape and that `shown ≤ total` | S |
| B4 | Sampling and heat: the 640-cell stratified sample, `routed` as a rate, `recent` as a decaying score | same as B3 | a pure function unit-tested: deterministic sample, decay halves on a stated schedule | S |

`recent` decays **in the engine**, not in the page. A page that integrates the decay
itself loses its heat on every reload, and two clients would disagree about the same
instant. The engine already carries a clock for its rate buckets.

### Part C — the page (v0.0.11)

| # | Slice | Touch points | Acceptance | Size |
|---|---|---|---|---|
| C1 | Stats page at `/` on the **serving** port: embedded assets (the `viz/` embedding pattern), one snapshot per second shared by every client, sections for decode/prefill, slots, queue, requests, totals | `crates/minfer-cli/src/server/mod.rs`, `.../server/stats.rs`, `.../server/assets/` | an e2e test fetches `/` from a live server and asserts each section anchor; assets are dependency-free | M |
| C2 | The experts panel: canvas hex grid, colour = tier, alpha = `recent`, edge = off-GPU, legend, the three percentages, `N of M shown` | `.../server/assets/`, `.../server/stats.rs` | a Node gate over the pure layout function (cell → position, no browser); a screenshot is review evidence | M |
| C3 | Dense fallback: cells = weight blocks by bytes, so the panel is meaningful before a MoE pack exists | same as C2 | the same Node gate, with a dense fixture | S |

**What the panel reads in v0.0.11.** With B2 deferred, every cell is VRAM and the legend
reads 100 % / 0 % / 0 %. That is the widget reporting a true fact about a model whose
experts all fit, not a placeholder. The brightness axis still answers a real question
during A5's bring-up: *which* experts does this prompt route to, and does every layer use
its full range or the same handful? That is the routing question that decides whether an
expert cache is worth having at all, so the map earns its place before the cache exists.

**What must not be built.** No front-end framework, no bundler, no SPA router. One page,
embedded, no build step; the `viz/` gate family (`scripts/check_viz_*.mjs`) is the
precedent for how its logic is tested without a browser.

---

## 5. Ordering and risk

**Critical path:** A1 → A2 → A3 → A5, with A0b in parallel (or resolved as "use llama.cpp's
packs"). B1 runs beside A1 (no behaviour change), B3/B4 and C1/C3 run beside A3, C2 after
B4. B2 is deliberately out of v0.0.11: Qwen3-MoE 30B-A3B at Q4_K_M is about 17–18 GB and
fits the 48 GB Metal box, so a cache buys nothing for the first target. It earns its place
with 235B-A22B, where the experts cannot all fit.

| Risk | Why it bites | Mitigation |
|---|---|---|
| A1's composition explodes the graph | `n_expert × n_layers` views per forward | A1 reports its node count; the oracle shrinks to one layer if the bound is exceeded, and A2 is what makes the full graph affordable |
| Determinism (D1) | a cache makes "same tokens" false in the last bits | the contract is written at B2, before the code; the no-cache path keeps its bit-identity gate |
| 3-D GGUF from another converter | expert dims and naming differ from the dense convention (`*_exps`, `expert_weights_scale`) | A0b pins one pack, records its provenance and hashes, and refuses anything else by name |
| The page costs per-request work | a stats page must not slow inference | one publisher, one snapshot per second, no per-node capture; the dev viz keeps that job |
| Metal's grouped matmul | no Mac on this box to verify | A3's Metal half is CI/macOS-gated exactly like the other Metal kernels; state it rather than assume it |

---

## 6. Non-goals

- MLA (Multi-head Latent Attention) and DeepSeek-R1 — v0.0.12, which *reuses* this work.
- An SSD tier, a peer-card tier, or multi-device expert placement. The tier vocabulary
  keeps room for them (`vram` / `ram` / `file` today) without implementing them.
- A general dashboard framework, a metrics database, or history beyond the page's own
  window.
- Making the expert cache bit-identical to the all-resident run — that is D1, and the
  honest answer is probably "it cannot be".

---

## 7. Where this is tracked

| Record | What it holds |
|---|---|
| roadmap §3.17, §3.29 | the backlog rows (MoE, and the page) |
| roadmap §2.7, §2.8 | the per-layer statements this plan changes |
| roadmap §6.3, §6.5, §6.8 | which release carries which slice |
| `MODEL-SUPPORT-ROADMAP.md` Tier 2 #1 | the family, its cost and its prerequisites |
| this page | the slices, their gates and their ordering |
