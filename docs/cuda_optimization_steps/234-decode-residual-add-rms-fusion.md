# 234 · #1189 — decode residual add: the add fuses into `rms_norm_quant_pad40`

> **Result**: the Qwen3-0.6B Q8_0 decode loop runs **56 `add_f32` launches + 56
> `rms_norm_quant_pad40` launches per token** (two residual boundaries per layer, 48/56/72/56/72/96
> for Qwen2.5-0.5B / Qwen3-0.6B / Qwen3-4B / Qwen2.5-7B / Qwen3-8B / Qwen2.5-14B). One launch now
> does both: `add_rms_norm_quant_pad40` writes `h = a + b` (the same per-element expression as
> `add_f32`), has warp 0 reduce `h` exactly as the shipped `rms_norm_quant_pad40`, then writes `y` and
> the pad40 q8_0 plane from `h` verbatim. `Op::RmsNorm` gains a CUDA-decode-only two-input form whose
> output is `[2*d, 1, 1, 1]` — `y` at offset 0 (so the recorded pad40 plane hits on the following
> matmul group's pointer) and `h` at offset `d`, exposed by a `residual_window` `Op::View` created
> after the `y` consumers. A CUDA-only `FusionPass` rule (`graph/add_rms.rs`) rewrites each decode
> `Add → RmsNorm` boundary in place when the whole layer stack is on CUDA; prefill, CPU and
> partial-offload graphs keep the unfused pair. The model builders are untouched, which keeps this
> CUDA-only change out of the Metal-path trigger list (`src/models/*/graph.rs`, #678). **`h` bits, `y` bits, pad40 used bytes and the following q8_0 MMVQ output bits are
> bit-identical** (new parity gate over 11 hidden sizes `d = 64..5120`, the no-q8 form, multi-row
> launchers, plus the two `graph::cuda_backend::tests::add_rms` gates), and the 0.6B Q8_0 / 0.5B Q4_K_M greedy
> identities are byte-identical across baseline, candidate and `MINFER_NO_DECODE_A_FUSE=1`.
> Microbenchmark (captured graph replay, exact shipped bodies, 5 alternating rounds): the
> three-phase kernel beats `add_f32` + `rms_norm_quant_pad40` at every hidden size — Qwen3-0.6B
> `d=1024` **122.94 → 94.17 µs/token** (−28.77 µs, −23.4 %), Qwen2.5-0.5B `d=896` **145.49 → 86.05**
> (−59.44, −40.9 %), Qwen3-4B **229.32 → 157.67** (−71.65, −31.2 %), Qwen2.5-7B **196.71 → 140.80**
> (−55.91, −28.4 %), Qwen3-8B **227.23 → 184.36** (−42.87, −18.9 %), Qwen2.5-14B **351.74 → 286.59**
> (−65.15, −18.5 %); the two alternative fusions regress at `d >= 4096`. Formal clean-window GB10
> A/B (5 alternating rounds × 3 reps, f16 KV, `n_ctx 4096`, zero optional-plane skips): primary
> Qwen3-0.6B Q8_0 `tg128` **301.31 → 304.15 tok/s = 1.0094× baseline** (bar ≥ 1.005
> **PASS**, per-round 1.0058–1.0102×, separated: min candidate 303.78 > max baseline 302.02, **1.0395× llama** in the same window); 0.5B Q4_K_M
> **1.0256×**, 0.6B Q4_K_M **1.0135×**, 7B Q4_K_M **1.0049×**, 7B Q8_0
> **0.9990×**, 8B Q8_0 **1.0017×**, 14B Q4_K_M **1.0019×** (bar ≥ 0.995 PASS);
> the prefill control Qwen3-0.6B Q8_0 `pp512` **1.0026×** (29,226.30 → 29,300.83 tok/s; bar ≥ 0.995 **PASS**; llama 24,455.78 tok/s). nsys decode census: `add_f32` **1,904 →
> 0**, `rms_norm_quant_pad40` **1,938 → 34** (layer 0's attention pre-norm), the new
> `add_rms_norm_quant_pad40` **0 → 1,904**, total launches **12,614 → 10,710**; the add family's
> 44.77 µs/token leaves the token while the new family adds 118.62. One new launch site
> (`add_rms_norm_quant_pad40`, **201 → 202**), no new `MINFER_*` knob, no ADR. Seven README decode
> rows and the SVG are refreshed. **Commit**: PR [#1191](https://github.com/yusiwen/minfer/pull/1191) merged as `29d910d5` (rebase): code + tests `71e3986f`, fixture `3c9f075a`, docs `29d910d5`. **ADR**: none — `Op::RmsNorm` keeps its
> id and the two-input form is a CUDA-decode-only extension of an existing op, with the unfused
> graph on every other backend, step and offload shape; no format, weight, KV or default change.
> **Date**: 2026-12-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) for the microbench,
> A/B, nsys and suites; `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8.93) for the A2000
> suite. **llama.cpp**: `ca3d5a3e1`. **Issue**:
> [#1189](https://github.com/yusiwen/minfer/issues/1189).

## 1. Background — the residual add in the decode census

The #1185 clean-window census (`~/.cache/minfer/1185/bench-gb10-final/nsys/`, 34 decode forwards,
`nsys --cuda-graph-trace=node`) puts Qwen3-0.6B Q8_0 decode at **12,614 launches** and 3.26 ms
kernel time per token. After the QKV spine, FFN and attention-output fusions, the largest remaining
non-weight families are:

| kernel family | µs/token | launches/token |
|---|---:|---:|
| `rms_norm_quant_pad40` | 109.22 | 1,938 |
| `attn_norm_rope_store_f32` | 81.12 | 952 |
| `gqa_attn_split_combine` | 69.20 | 952 |
| `gqa_attn_split_partial` | 52.86 | 952 |
| **`add_f32`** | **47.29** | **1,904** |
| `swiglu_quant_pad40` | 37.48 | 952 |

Every layer has two residual boundaries: `h = residual + wo` (before the FFN norm) and
`h = residual + ffn_out` (before the next layer's attention norm, or the output norm at the last
layer). Each is a flat `add_f32` copy of the hidden state. The next `rms_norm_quant_pad40`
immediately re-reads that vector to reduce it and write the q8_0 pad40 plane. Fusing the two
removes one launch per boundary and one full read+write of `h` per pair
(the producer still writes `h`, because the residual stream is read again by the following add and
by the output norm).

## 2. Microbenchmark — three phases, five variants, every variant bitwise

`~/.cache/minfer/addrnq/microbench.cu` copies the shipped `add_f32` and `rms_norm_quant_pad40`
bodies verbatim and replays `2 * n_layer` boundaries per token in a captured CUDA graph (5
alternating rounds; `d` values of the measured models):

- **V1** — warp 0 reads `a + b` twice: once for the reduction and once to write `h`, then the
  epilogue reads `h`.
- **V2** — one reduction pass over `a`/`b`, then every thread recomputes `a + b` to write `h` and
  `y`/q8.
- **V3** — three phases: (1) all threads write `h = a + b`; (2) warp 0 reduces `h` exactly as the
  shipped producer; (3) all threads write `y`/q8 from `h`.
- **V3nw** — V3 without the `y` write (to measure the dead-write skip).
- **rms_only** — the shipped producer alone, same launch count.

| shape | d | pairs | add+rms | V1 | V2 | **V3** | V3nw | rms only | V3 save |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 896 | 48 | 145.49 | 114.86–116.79 | 113.42–115.54 | **86.05** | 85.98 | 110.65 | **−59.44 (−40.9 %)** |
| Qwen3-0.6B | 1024 | 56 | 122.94 | 92.63–93.49 | 90.16–92.12 | **94.17** | 92.14 | 81.96 | **−28.77 (−23.4 %)** |
| Qwen3-4B | 2560 | 72 | 229.32 | 207.14–209.13 | 205.91–208.67 | **157.67** | 155.59 | 176.05 | **−71.65 (−31.2 %)** |
| Qwen2.5-7B | 3584 | 56 | 196.71 | 192.32–192.62 | 193.91–194.66 | **140.80** | 139.21 | 155.59 | **−55.91 (−28.4 %)** |
| Qwen3-8B | 4096 | 72 | 227.23 | 229.28–230.31 | 233.37–233.78 | **184.36** | 184.28 | 174.01 | **−42.87 (−18.9 %)** |
| Qwen2.5-14B | 5120 | 96 | 351.74 | 372.57–374.62 | 362.35–364.40 | **286.59** | 280.46 | 280.46 | **−65.15 (−18.5 %)** |

V1 and V2 lose at `d >= 4096`: the extra loads of `a`/`b` from warp 0 or the recompute path cost
more than the saved launch. V3 wins at every size and is the shipped shape. `V3nw` is within
0.1–6 µs of V3 (≤ 0.8 µs at 0.6B), so the dead `y` write is **not** skipped: the residual stream
is read by the next add, and `y` is needed by consumers outside the pad40 window (e.g. a non-MMVQ
dispatch or `MINFER_NO_DECODE_A_FUSE=1`). The bound `h/y/q8` bytes are bitwise equal to the
unfused pair in every variant (the microbench compares all three per hidden size).

## 3. Implementation

- **`src/cuda/kernels/ops_elementwise.cu`** — new `add_rms_norm_quant_pad40(a, b, w, h, y, q8, d,
  eps, n)` and its launcher `launch_add_rms_norm_quant_pad40` (block width
  `rms_norm_quant_pad40_block(d)`; new launch site `launch:add_rms_norm_quant_pad40`). Phase 1
  writes `h4[i] = a4[i] + b4[i]` with `add_f32`'s expression; phase 2 is the shipped warp-0
  reduction (`#pragma unroll 8`, `warp_reduce_sum`, `rsqrtf(ss / d + eps)`); phase 3 is the shipped
  epilogue from `h4`. `q8 == nullptr` skips only the plane.
- **`src/cuda/methods/gpu_act.rs`** — extern declaration plus
  `add_rms_norm_quant_on_gpu(a, b, w, h, y, d, n, eps, quant)`: grows `buf_q8_decode` and records
  the plane against `y` when `quant`, else passes null and records nothing (the
  `MINFER_NO_DECODE_A_FUSE=1` shape). The d35 parity gate pins both behaviours.
- **`src/graph/add_rms.rs`** (new) — the fusion rule. It rewrites a candidate `Add -> RmsNorm` pair
  **in place**: the `Add` slot becomes the fused two-input `Op::RmsNorm` (`[2*d, 1, 1, 1]`: y at
  offset 0, h at offset `d`) keeping the norm's weight metadata and `eps`; the `RmsNorm` slot
  becomes the residual window (`Op::View` offset `d`, alias `{src, offset}`) — or a zero-offset `y`
  view when the residual has no other reader (the output norm); every `y` reader is rewired to the
  fused node and every other reader of the add to the window. Node ids, node count and build order
  are unchanged and no dead nodes are created. The gate is structural and all-or-nothing: every
  non-input node is CUDA (full-GPU), every layer-tagged node has `out_shape[1] == 1` (excludes the
  G3 tail graph whose output-norm boundary is `[d, 1, 1, 1]` while its layers are prefill-shaped),
  the backend advertises `FusedOp::AddRmsNorm`, candidate shapes are `[d, 1, 1, 1]` f32 with
  `d % 32 == 0`, the norm's consumers are only the matmul-group nodes that accept a `2*d` buffer
  (`MatMul`, `FusedFFN`, `FusedQKV`, `FusedQkvNorm`), and the add's other consumers are candidate
  adds (the residual chain). Anything else keeps the graph unfused.
- **`src/graph/ops.rs` / `fusion.rs` / `mod.rs`** — `FusedOp::AddRmsNorm`; `FusionPass::run` calls
  the rule after the SwiGLU rewrite. `docs/COMPUTE-GRAPH-DESIGN.md` §5.2 carries the rule's
  contract.
- **`src/graph/cuda_backend.rs`** — the `Op::RmsNorm` arm's two-input branch (validation, `y_ptr =
  base`, `h_ptr = base + d`, `add_rms_norm_quant_on_gpu(..., quant = !no_decode_a_fuse())`);
  `supports_fused` claims `FusedOp::AddRmsNorm`; `set_fused_a_map` excludes only the two-input
  `RmsNorm` from the prefill maps (SwiGLU and Attn are multi-source and unchanged); and the
  `MmqCache` preserve set gains `Op::View` — a view is a no-op alias, so a zero-offset view keeps
  the producer's pointer and its `y` consumers hit the recorded plane, while a non-zero offset
  changes the pointer and a window consumer misses and quantizes from its own address.
- **`src/cuda/issue162_tests/sites.rs`** / **`tests/fixtures/cuda_launch_sites.tsv`** — the new site
  driven by the union test; the fixture is regenerated (202 sites; `ops_elementwise.cu` rows shift
  with the inserted kernel).
- **Tests** — `src/cuda/d35_probe_tests.rs::cuda_add_rms_norm_quant_pad40_fused_bitwise` (h/y bits,
  pad40 used bytes, q8_0 MMVQ output over 11 hidden sizes; the `quant = false` path; MmqCache record
  assertions; `n = 3` launcher rows); `src/graph/cuda_backend/tests/add_rms.rs` with
  `decode_add_rms_fusion_topology_and_gates` (Qwen3-0.6B Q8_0 + Qwen2.5-0.5B Q4_K_M through the
  production `build -> assign -> FusionPass` pipeline: 2·L fused nodes, no `Op::Add`, the
  `2·L - 1` offset-`d` windows + one zero-offset output view, shape/alias checks, lm_head through
  the output view; prefill both shapes, partial offload and CPU unfused) and
  `fused_add_rms_graph_matches_unfused_and_view_preserves_plane` (synthetic two-boundary graph: fused
  output bit-identical to unfused; the residual-window View preserves the recorded pad40 plane).

## 4. Formal GB10 A/B, identity and nsys

Clean window (`~/.cache/minfer/1189/bench-gb10-final-v2/`; page cache dropped, GPU idle; baseline =
master tree binary `ca5298b4…` — the #1185 candidate, whose `src/crates` tree equals master
`65880449`; candidate = this branch's binary `b0a13373…`; 5 alternating rounds × 3 reps, f16 KV,
`n_ctx 4096`, zero optional-plane skips on every cell):

| cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 tg128 (primary) | 301.31 | **304.15** | **1.0094×** | 292.60 | 1.0395× |
| Qwen2.5-0.5B Q4_K_M tg128 | 417.98 | 428.69 | 1.0256× | 396.76 | 1.0805× |
| Qwen3-0.6B Q4_K_M tg128 | 403.88 | 409.35 | 1.0135× | 367.07 | 1.1152× |
| Qwen2.5-7B Q4_K_M tg128 | 54.96 | 55.23 | 1.0049× | 47.81 | 1.1553× |
| Qwen2.5-7B Q8_0 tg128 | 30.91 | 30.88 | 0.9990× | 31.02 | 0.9953× |
| Qwen3-8B Q8_0 tg128 | 28.81 | 28.86 | 1.0017× | 29.04 | 0.9940× |
| Qwen2.5-14B Q4_K_M tg128 | 26.20 | 26.25 | 1.0019× | 24.20 | 1.0846× |
| Qwen3-0.6B Q8_0 pp512 (prefill control) | 29,226.30 | 29,300.83 | 1.0026× | 24,455.78 | 1.1981× |

Bar verdicts: primary 301.31 → 304.15 = **1.0094×** (bar ≥ 1.005 **PASS**; floor ≥ 0.995
**PASS**). Every control ≥ 0.995, so all pass (0.9990× 7B Q8_0, 1.0019× 14B Q4_K_M, 1.0017×
8B Q8_0, 1.0049× 7B Q4_K_M, 1.0135× 0.6B Q4_K_M, 1.0256× 0.5B Q4_K_M). The prefill control ≥ 0.995
also passes (1.0026×; the non-decode graph is unchanged, as the topology gate shows). Zero optional-plane skips
(73/253/367/394/396/506/628 admitted on the seven decode cells).

**Greedy identity** (`.../identity/`): Qwen3-0.6B Q8_0 (134 prompt tokens) and Qwen2.5-0.5B Q4_K_M
(155 prompt tokens) produce identical 20-token greedy continuations on baseline, candidate and
`MINFER_NO_DECODE_A_FUSE=1` (sha256 `04c38178…` and `581f1aff…`).

**nsys decode census** (`.../nsys/`, node trace, `bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`,
34 forwards): baseline total **12,614** launches (`add_f32` 1,904, `rms_norm_quant_pad40` 1,938,
`add_rms_norm_quant_pad40` 0, `gqa_attn_split_combine` 952, `quantize_q8_0_pad40` 0); candidate
**10,710** launches (`add_f32` **0**, `rms_norm_quant_pad40` **34**,
`add_rms_norm_quant_pad40` **1,904**, `gqa_attn_split_combine` 952, `quantize_q8_0_pad40` 0).
Family times: `add_f32` 44.77 → 0 µs/token, `add_rms_norm_quant_pad40` 0 → 118.62
µs/token, `rms_norm_quant_pad40` 104.35 → 2.14 µs/token (layer 0 only). Combined add + rms
149.12 → 120.76 µs/token; total kernel 3,145.8 → 3,153.4 µs/token (single-pass census, within the
±1 % cross-family noise; the add+rms families are the targeted pair).

## 5. Verification — tests, mutations, suites, A2000

- **Parity gate**: `cuda_add_rms_norm_quant_pad40_fused_bitwise` — **1 passed / 0 failed** on GB10
  and on the A2000 (both boxes); `graph::cuda_backend::tests::add_rms::decode_add_rms_fusion_topology_and_gates`
  and `::fused_add_rms_graph_matches_unfused_and_view_preserves_plane` — **1/0** each on both boxes.
- **Mutations** (`~/.cache/minfer/1189/logs/mutations.log` for M1–M4; `.../mutation-m5.log` for the
  wiring mutation): each single-line edit turns its gate red, then the good source is restored:

| mutation | change | expected | result |
|---|---|---|---|
| M1 | `h4[i] = a + b` → `h4[i] = a` (residual drops the update) | parity red | **FAILED 0/1** (rc=101), `d=64: fused residual h not bit-identical` |
| M2 | reduction reads `h4` → `a4` | parity red | **FAILED 0/1** (rc=101), `d=64: fused rms y not bit-identical` |
| M3 | epilogue reads `h4` → `a4` | parity red | **FAILED 0/1** (rc=101), `d=64: fused rms y not bit-identical` |
| M4 | `rsqrtf(ss/d + eps)` → `rsqrtf(ss/d + 2*eps)` | parity red | **FAILED 0/1** (rc=101), `d=64: fused rms y not bit-identical` |
| M5 (wiring) | `graph/add_rms.rs`: residual-window offset `d` → `0` | window-offset/count assertions red | **FAILED 0/2** (rc=101), `one residual window + one output y view` (0,2 vs 1,1) and `2*n_layer-1 residual windows at offset d` (0,56 vs 55,1) |
| restore | good source rebuilt | green | parity **1/0**; graph gates **2/0** after M5 (rc=0); source clean |

- **Suites**: GB10 CUDA `scripts/cuda_test.sh --no-fail-fast` engine lib **741 / 0 / 23**, all
  targets **955 / 0 / 64**; A2000 (nuc11, CUDA 12.8.93, A2000 UUID pinned) engine lib **743 / 0 /
  24**, all targets **957 / 0 / 65**; real-model gates **35 / 0** on both the 0.5B and
  Qwen3-0.6B Q8_0 configs on both boxes; `MINFER_TEST_ISSUE162=1` **5 / 0** and **202 / 202**
  sites; `compute-sanitizer --tool memcheck` on the three new tests (`add_rms::` + the parity
  gate) **3 / 0 with 0 errors**;
  CPU suites unchanged (no CPU source changed; the new tests are `#[cfg(feature = "cuda")]`).
- **Docs**: all doc gates green (links, hashes + selftest, line anchors 0 missing, counts,
  includes, copies, citations, pins, anchor drift 0 stale, status, baselines + selftest, book
  build/links/coverage, figures `--strict`, ADR, env vars, support matrix, dead code, source
  layout, `git diff --check`); README figure rendered in headless Chromium at 1120 CSS px 2× DPR
  in light and dark (`~/.cache/minfer/1189/svg/{light,dark}.png`).

## 6. README refresh, ledger and scope

Seven README decode rows were refreshed from this window (0.5B Q4_K_M, 0.6B Q8_0/Q4_K_M, 7B
Q4_K_M/Q8_0, 8B Q8_0, 14B Q4_K_M), the SVG regenerated and rendered, and the README decode
paragraph and window list updated. `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml` moved
to 741/955 (GB10) and 743/957 (A2000). SUMMARY/index/`CUDA_OPTIMIZATION.md`/
`CUDA-DECODE-CAMPAIGN.md` landed rows, shifted anchors were repointed, and walkthrough
verification pins were updated. The #1157 branch record was renumbered 234 → 235 (branch
`fix/1157-c4-pre-divergence`, record 235) before this record took 234.

## 7. Follow-ups and lessons

- **Qwen2 `Op::FusedQKV` clears the `MmqCache`** even when the fused producer just recorded the
  pad40 plane, so the Qwen2 homogeneous-QKV decode models (7B Q8_0) still pay a standalone
  activation quantize per layer. Not in this change (a separate window entry, filed as
  [#1190](https://github.com/yusiwen/minfer/issues/1190)).
- #1135/#1142 remain open for the Qwen3 Q8_0 gap; the remaining Qwen3-0.6B decode non-weight
  families are `attn_norm_rope_store_f32` (952, 81.1 µs/token), `gqa_attn_split_combine` (952,
  69.2 µs), `gqa_attn_split_partial*` (1,904, 79.4 µs), `swiglu_quant_pad40` (952, 37.5 µs).
- #1149 (RoPE cos/sin table), #1151's `od = 1024` residual, #1170 (A2000 7B prefill) and the
  24-cell README window are unchanged.
- Lesson: the two-input form's `h` half has to be windowed **after** the `y` consumers. An earlier
  builder-side wiring created the View eagerly, which would have cleared the `MmqCache` plane the
  fused node had just recorded and silently paid the standalone quantize back. The final design
  instead puts `Op::View` into the preserve set (a view writes nothing) and lets the in-place
  `FusionPass` rule place the window in the norm slot. The FusedQKV finding is the same window
  question one layer down.
- Lesson (process): the first draft edited `src/models/{qwen2,qwen3}/graph.rs`, which made
  `classify_changes` report `metal=true`: a CUDA-decode-only change would have needed a MacBook
  record for the Metal-path gate (#678) with the MacBook unreachable. Moving the fusion into a
  CUDA-only `FusionPass` rule (and the gates into `graph/cuda_backend/tests/`) keeps the change in
  non-Metal-trigger paths: the builders still emit the exact unfused graph on every backend, and
  the classifier reports `metal=false`.
