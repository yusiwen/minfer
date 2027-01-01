# 217 · #1135 — Qwen3 homogeneous concat decode QKV epilogue + concat `MmqCache` preserve (primary ratio bars MISSED)

> **Result**: the homogeneous concat `FusedQkvNorm` arm on CUDA now runs the #1109
> `attn_norm_rope_store` epilogue for f32/f16 KV and preserves the `MmqCache` plane its pre-norm
> recorded. Qwen3-0.6B Q8_0 `tg128` **288.0 → 293.7 tok/s (+1.98 %, 1.0198× baseline)**, but that
> **misses both pre-registered primary bars** (candidate/baseline **≥ 1.03**, candidate/llama
> **≥ 1.00**; same-window llama was **302.2** tok/s, so the ratio is **0.9719×**). Qwen3-0.6B Q4_K_M
> `tg128` **375.7 → 380.3 tok/s (+1.21 %, 1.0121× baseline, 0.9903× llama)** — the ≥ 1.00
> candidate/baseline bar passes (not separated: one 376.1 round); all controls pass and greedy
> identity is identical. The launch model is exactly as registered: decode census
> **Q8_0 19,142 → 16,286** (563 → 479/token, −84) and **Q4_K_M 18,666 → 17,238** (549 → 507/token,
> −42), prefill **1,300 → 1,300**; all six nsys `expect` sets pass. The window is stable (no
> bimodality), so the primary miss is a magnitude miss, not window drift. Logits and every layer's
> K/V cell payloads are bit-identical (f16 + f32 KV; Q8_0 prefill + 4 greedy steps, Q4_K_M prefill +
> 8 steps), and the packed q8_0 KV concat arm keeps its pre-#1135 chain.
> **Bar** (pre-registered 2026-12-28 in `scripts/bench_cells/1135-gb10.toml` at commit `7d735c6`
> and on issue #1135 before the candidate window): Qwen3-0.6B Q8_0 `tg128` candidate/llama
> **≥ 1.00** and candidate/baseline **≥ 1.03**; Qwen3-0.6B Q4_K_M `tg128` candidate/baseline
> **≥ 1.00**; controls (Qwen3 Q8_0/Q4_K_M pp2048, Qwen2.5-0.5B/7B/14B Q4_K_M tg128)
> candidate/baseline **≥ 0.99** — **2/7 bars missed** (both primary Q8_0 ratio bars); 5/7 pass.
> **Commit**: candidate `184ff34` (fixture `7d735c6`; `184ff34` is a `rustfmt`-only commit on the
> measured `aa8474d`; both binaries have identical `.text`, see §4.1). **Base**: post-#1109 master
> `a69dd07` (baseline binary `42d6f8a2…`). **Date**: 2026-12-28. **Box**: `dgxspark` (aarch64, GB10
> sm_121, CUDA 13.0, Rust 1.100.1). **Issue**: [#1135](https://github.com/yusiwen/minfer/issues/1135).

## 1. Background — what the concat arm ran before #1135

Qwen3-0.6B files are all-homogeneous or mixed per layer. Q8_0 is 28/28 homogeneous concat;
Q4_K_M is 14 mixed (q4_K q/k + q6_K v, handled by #1109) + 14 homogeneous q4_K (the concat class).
The #200 concat arm ran, per decode layer:

1. `rms_norm_quant_pad40` pre-norm (outside the QKV-spine count, in the common census);
2. a standalone `quantize_q8_0_pad40` — the concat `FusedQkvNorm` node cleared the `MmqCache` its
   pre-norm had just filled, so the concat matmul missed;
3. the concat matmul;
4. two in-place `rms_norm_f32` launches (q and k per-head QK-norm);
5. the no-bias `attn_rope_store` epilogue (rope q/k + K/V store).

The QKV spine therefore cost **5** launches on an MMVQ decode tier (4 on the f32-kernel tier, no
standalone quantize), and the full 34-forward census was Q8_0 **563/token** (19,142) and Q4_K_M
**549/token** (18,666). The issue's lever was to fold steps 2/4/5 into one `attn_norm_rope_store`
launch (the #1109 kernel) and to preserve the pre-norm's `MmqCache` plane so the concat matmul hits
it. That brings the concat spine to **2 launches/layer** (concat matmul + epilogue).

## 2. Design and implementation

- **Reuse the #1109 epilogue kernel.** `attn_norm_rope_store_f32` already implements exactly the
  arithmetic the concat arm needs (shared `minfer_rms_norm_scale/_apply` helpers, `minfer_rope_pair`,
  and the same K/V store conversions at `cells[0]`). No kernel or launch site was added. The only
  difference is where its q/k/v sections come from: three separate matmul outputs for `Mixed`, one
  concat matmul output for `Concat`. The kernel's 256-thread grid and device-side `positions[0]` /
  `cells[0]` reads keep it capture/replay-safe.
- **CUDA backend (`src/graph/cuda_backend.rs`).** The `FusedQkvNormWeights::Concat` arm runs the
  concat matmul, then branches on `kv_layout`. f32/f16 KV calls `attn_norm_rope_store` with
  `q_ptr`, `k_sec`, `v_sec`, the per-head norm weights and `meta.nqt/nkt/hd/eps`; packed q8_0 KV
  keeps the old two `rms_norm` launches + `attn_rope_store_q8_0` unchanged. The preserve rule is
  now: `MatMul`, `FusedFFN`, `FusedQkvNorm::Mixed`, and `FusedQkvNorm::Concat` **only when
  `kv_layout != KV_LAYOUT_Q8_0`**; every other node still clears the cache. The packed concat arm
  keeps its clear-then-quantize stream.
- **Qwen3 builder (`src/models/qwen3/graph.rs`).** Every fused node whose internal matmul preserves
  the `MmqCache` plane now declares the shared `cells` input before its pre-norm: the mixed arm and
  the f32/f16 concat arm on CUDA. Without that, layer 0's CPU `cells` input would sit between the
  pre-norm and `FusedQkvNorm`, and the split-boundary `retire` would clear the cache (the same
  failure #1109 fixed for the mixed arm). Metal and the packed q8_0 concat arm keep the lazy layout,
  so Metal's graph is unchanged.
- **No format/default/plane change.** No new weight, plane, env default, op id or metadata variant;
  Metal is untouched (the new path is CUDA execution only).

## 3. Why the gain is +2 %, not the +3–5 % the ticket expected

The launch model passed exactly. But inside a CUDA Graph replay, the removed launches do **not** carry
the 1.3–1.7 µs/launch host-gap cost measured in the un-graphed D3 campaign: the graph launches the
whole split, so a removed launch saves its **kernel time**, not a per-launch host gap. The nsys
kernel-time decomposition shows this directly:

| family (`34` forwards) | Q8_0 baseline | Q8_0 candidate | Δ/token | Q4_K_M baseline | Q4_K_M candidate | Δ/token |
|---|---:|---:|---:|---:|---:|---:|
| `rms_norm_f32` | 1,904 / 2.589 ms | 0 | **−76.1 µs** | 952 / 1.268 ms | 0 | **−37.3 µs** |
| `attn_rope_store` | 952 / 1.324 ms | 0 | **−38.9 µs** | 476 / 0.667 ms | 0 | **−19.6 µs** |
| `quantize_q8_0_pad40` | 1,904 / 2.334 ms | 952 / 1.307 ms | **−30.2 µs** | 1,428 / 1.801 ms | 952 / 1.307 ms | **−14.5 µs** |
| `attn_norm_rope_store` | 0 | 952 / 2.642 ms | **+77.7 µs** | 476 / 1.358 ms | 952 / 2.739 ms | **+40.6 µs** |
| **tail net** | | | **−67.5 µs** | | | **−30.8 µs** |
| weight kernels (q4_K/q6_K/q8_0) | 1,938+1,904 / 92.31 ms | — | −15.6 µs (noise) | 3,808+986 / 62.40 ms | — | +35.4 µs (noise) |
| **total kernel time/token** | **3.366 ms** | **3.275 ms** | **−90.5 µs** | **2.449 ms** | **2.463 ms** | **+14.9 µs** |
| wall time/token (5-round median) | 3.472 ms | 3.405 ms | **−67.3 µs** | 2.662 ms | 2.630 ms | **−31.9 µs** |

- **Q8_0:** the tail's **−67.5 µs/token** matches the wall delta (**−67.3 µs/token**) almost exactly.
  The weight kernels happened to run ~15 µs/token faster in the candidate capture (clock/noise), so
  the total kernel delta is −90.5 µs, but the wall follows the tail saving. The primary bar needed
  **≥ 3 % baseline** (≈ −101 µs/token) and **≥ 1.00× llama** (baseline/llama was 0.953×; ≈ −140 µs
  at this window's llama 302.2 tok/s), more than this lever's kernel-time budget.
- **Q4_K_M:** the tail's **−30.8 µs/token** matches the wall's **−31.9 µs/token**. The weight-kernel
  kernel-time sum happened to be ~35 µs/token slower in this capture, so the total kernel time looks
  +14.9 µs while the wall still improves 1.21 %.
- The launch reduction is real and exactly as registered. The ticket's target assumed the removed
  launches would also recover host/graph-gap time, which a captured decode graph does not pay.
  The remaining Qwen3-0.6B fixed cost is elsewhere: **84 `f32_bits_to_i32` launches/token**
  (≈ 67 µs/token kernel time, unchanged here; D2 / [#1142](https://github.com/yusiwen/minfer/issues/1142)),
  **28 attention-output `quantize_q8_0_pad40`** launches/token, and the attention/epilogue kernels
  themselves.

## 4. Verification

### 4.1 Correctness gates (GB10, 2026-12-28)

- `models::qwen3::graph::tests::cuda_fused` — **2 passed / 0 failed**:
  - Q8_0 gate (rewritten): f16, f32 and packed q8_0 KV; topology (all 28 layers concat, 0
    `QkNorm`/`RoPE`/`KvcacheStore`, 4n+1 matmuls), launch model (2/layer on f16/f32, 5 on packed),
    and no `Input` node between any fused node's pre-norm and `FusedQkvNorm` on f16/f32. Prefill + 4
    greedy decode steps have bit-identical logits, and all 28 layers' written K/V cell payloads are
    bit-identical on f16/f32;
  - Q4_K_M gate (updated): 14 mixed + 14 concat; mixed 4 + concat 2 = 84 QKV-spine launches
    (vs 252 fused-off, vs post-#1109 126, incremental 42), plus the packed-q8_0 fallback graph.
    Prefill + 8 greedy steps have bit-identical logits, and all 28 layers' K/V cell payloads are
    bit-identical (f16 + f32).
- Kernel-level differential `cuda_mixed_qkv_norm_rope_store_epilogue_matches_the_unfused_chain`
  (`src/graph/cuda_backend/tests/kv.rs`) still passes. It now pins both the mixed and concat
  epilogues' shared kernel. `cuda_qkv_norm_epilogue_matches_the_cpu_quantizer` still passes.
- Full CUDA suite (`scripts/cuda_test.sh --no-fail-fast`): **927 passed / 0 failed / 64 ignored**
  (engine lib 713/0/23; CLI bin 168/0/35; integration 46/0/6), identical to the `a69dd07` baseline
  (`EXIT=0`).
- **Formatting-only rebuild:** CI's `test-linux-cpu` fmt gate flagged four wrapped expressions; commit
  `184ff34` is `rustfmt` only. The pre-format measured binary `351bb8c9…` and the final build
  `a66d02e4…` have bit-identical `.text` (`sha256 fffddd799…`), differing only in non-code metadata, so
  the formal window transfers unchanged. `rustfmt --check` on the changed files is clean.
- **Gate mutation:** disabling the concat `precreate_cells_input` gate (keeping only the mixed arm's
  precreate) makes the Q8_0 gate fail with `[f16] input 'cells' sits between a concat
  FusedQkvNorm's pre-norm and the node; that split boundary clears the MmqCache` (Q4_K_M mixed gate
  1 passed, Q8_0 concat gate 1 failed); restoring the gate returns **2 passed / 0 failed**.
- Real-model gates (`FEATURES=cuda scripts/real_model_gates.sh`): 0.5B **35 passed / 0 failed /
  0 ignored** (101.07 s); Qwen3-0.6B Q8_0 **35 passed / 0 failed / 0 ignored** (123.26 s).
- compute-sanitizer (`--tool memcheck --target-processes all --error-exitcode 1`): kernel gate
  **1 passed / 0 failed, 0 errors**; both real-model fused-QKV gates (`cuda_fused`, matching the
  Q8_0 and Q4_K_M tests) **2 passed / 0 failed, 0 errors** (`--error-exitcode 1`, exit 0).
- `MINFER_TEST_ISSUE162=1` launch-site audit: **5 passed / 0 failed**, **190/190** sites
  (`check_cuda_launch_returns.py --check-fixture` also passes; no new site).
- Cross-GPU nuc11 (RTX A2000 12 GB, CUDA 12.8, Rust 1.97.1, fresh clone at `aa8474d`, pre-rustfmt;
  `184ff34` is formatting-only):
  `models::qwen3::graph::tests::cuda_fused` **2/2**, kernel epilogue **1/1**, CPU-quantizer
  epilogue **1/1**, issue162 **5/5** (190/190 sites, 178/178 unique tokens, 0 missing/extra; the
  pre-existing CUDA 12.8 error-name dual acceptance #1129 did not fail); all targeted tests had
  0 skipped models. A2000 smoke (`bench -p 0 -n 64 -r 3`, f16 KV, 3 alternating rounds, 12/12 runs
  exit 0, zero optional-plane skips): Q8_0 **217.48 → 221.37 tok/s (+1.79 %**, per-round
  `1.0138/1.0227/1.0172`), Q4_K_M **254.24 → 256.09 (+0.73 %**, per-round
  `1.0070/1.0088/1.0061`). This is a smoke, not a bar verdict; A2000's Q4_K floor is 2048, so its
  Q4_K_M concat arm goes 4 → 2 launches (−28/token) vs GB10's 5 → 2 (−42).
- **Mac verification (Metal path; user-run, log `/home/yusiwen/minfer-1135-mac-test.log`):**
  `macbook (macOS 27.2.1 build 26B131, arm64, Apple M4 Pro)` / 2026-12-28 / commit `ae8fbd1`
  (the only source difference to final head `ce97f35` is the rustfmt-only `184ff34`; both builds have
  identical `.text`) / `cargo test --release --no-fail-fast -- --test-threads=1` →
  **877 passed / 0 failed / 60 ignored** (engine lib 650/0/19; CLI bin 168/0/35; integration 46/0/6;
  doc-tests 2/0/0); `metal_backend::tests::fusion_shape` **3/3 passed** (including
  `metal_fused_qkv_norm_refuses_nt_other_than_one`). The change is CUDA-only in behavior; the
  classifier flags `metal=true` only because `src/models/qwen3/graph.rs` changed.

### 4.2 A/B fixture (`scripts/bench_cells/1135-gb10.toml`, output `/tmp/bench-1135`)

Protocol: 5 strict alternating rounds × 3 reps, f16 KV, `n_ctx=4096`, default env; medians of the
5 round medians. Baseline = post-#1109 master binary `42d6f8a2…` (`a69dd07`); candidate =
`aa8474d` binary `351bb8c9…` (final formatted commit `184ff34` builds `a66d02e4…` with identical
`.text`); llama.cpp `ca3d5a3e1` (`ba18aeb9…`, same binary as records 215/216).
Model files evicted from page cache before the window; free memory was 108 GiB of 121 GiB; all 90
cell logs have **zero** `optional weight plane ... skipped` lines. `--strict-bars` **failed with
2 bar misses**; command/provenance/identity failures were 0.

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B Q8_0 `tg128` | 288.0 | **293.7** | 302.2 | **1.0198×** | **0.9719×** | **MISS** ≥1.03 / **MISS** ≥1.00 |
| Qwen3-0.6B Q4_K_M `tg128` | 375.7 | **380.3** | 384.0 | **1.0121×** | 0.9903× | PASS ≥1.00 |
| Qwen3-0.6B Q8_0 `pp2048` | 28,385.1 | 28,386.5 | 23,202.4 | **1.0000×** | 1.2234× | PASS ≥0.99 |
| Qwen3-0.6B Q4_K_M `pp2048` | 29,517.3 | 29,611.4 | 22,482.6 | **1.0032×** | 1.3171× | PASS ≥0.99 |
| Qwen2.5-0.5B Q4_K_M `tg128` | 405.0 | 404.9 | — | 0.9998× | — | PASS ≥0.99 |
| Qwen2.5-7B Q4_K_M `tg128` | 54.4 | 54.4 | — | 1.0000× | — | PASS ≥0.99 |
| Qwen2.5-14B Q4_K_M `tg128` | 26.1 | 26.1 | — | 1.0008× | — | PASS ≥0.99 |

- **Honest bar verdicts:** the primary Q8_0 bars both miss (by 1.0 pp on baseline and 2.8 pp on
  llama). The Q8_0 rounds are separated and tight (baseline 287.6–288.8, candidate 293.1–294.4,
  llama 301.6–302.8), so the miss is not bimodality or a window artifact. Q4_K_M passes its ≥1.00
  gain bar at 1.0121×, but the gain is not reported as separated (candidate rounds 380.2–380.9 plus
  one 376.1; baseline 375.3–376.2). No bar was moved; the candidate was not adjusted after the
  window.
- **Greedy identity:** `identity-134.txt` (134 prompt tokens) × 20 tokens identical baseline vs
  candidate — Q8_0 `04c38178…`, Q4_K_M `d3636ae6…`; expected prompt tokens matched.
- **Window hygiene:** first/only window; no host build or suite ran during it; the host's Ollama
  daemon was idle and no GPU compute processes were present at preflight. The window was not
  bimodal (all cell rounds tight except the Q4_K_M candidate outlier above).

### 4.3 nsys launch census (`graph_trace="node"`, `MINFER_BENCH_WARMUP_MS=0`, 34 `nt==1` forwards)

All six `expect` sets pass (family counts in the fixture):

| arm | Q8_0 total | Q8_0/token | Q4_K_M total | Q4_K_M/token | prefill |
|---|---:|---:|---:|---:|---:|
| baseline | 19,142 | 563 | 18,666 | 549 | 1,300 |
| candidate | **16,286** | **479** | **17,238** | **507** | 1,300 |

Families (per token): Q8_0 `rms_norm_f32` 56→0, `attn_rope_store` 28→0,
`attn_norm_rope_store` 0→28, `quantize_q8_0_pad40` 56→28, `f32_bits_to_i32` 84→84; Q4_K_M
`rms_norm_f32` 28→0, `attn_rope_store` 14→0, `attn_norm_rope_store` 14→28,
`quantize_q8_0_pad40` 42→28, `f32_bits_to_i32` 84→84; q4_K/q6_K matmul counts are unchanged
(112 + 29/token Q4_K_M). The Q8_0 weight-kernel families are not separate fixture families, and
the total moves only by the −84 spine/tail launches. Kernel-time details are in §3.

### 4.4 README Performance window

The two Qwen3-0.6B rows are refreshed from this formal window (same-window llama above); the other
six rows remain record 216's window, and the README says so explicitly. Qwen3 Q8_0 decode is
**0.972× llama** (up from record 216's 0.965×) and Qwen3 Q4_K_M decode is **0.990×** (up from
0.987×); prefill rows are 1.223× / 1.317×. The SVG is regenerated from the mixed-source table with
the record-216/217 footer and checked.

### 4.5 Other gates

- `bench_matrix.py --selftest` **0 failures**; `check_cuda_launch_returns.py --selftest`
  **5 cases pass** and `--check-fixture` **190 sites**; `check_source_layout` (both roots),
  `check_dead_code_annotations`, `check_adr`, `check_support_matrix`, `check_env_vars`,
  `check_agents_size`, `check_baselines --check`, `check_status --check`, doc gates
  (`check_docs_links`, `check_doc_line_anchors`, `check_doc_pins`, `check_anchor_drift`,
  `check_doc_includes`, `check_doc_hashes`, `check_doc_code_copies`, `check_doc_citations`,
  `check_doc_counts`, `check_book_coverage`, `check_figures --strict`, `check_figures_tests`),
  mdBook 0.4.37 `build_book.sh` and `check_book_links`: **all pass**; `rustfmt --check` on the changed
  Rust files: clean. `check_dead_code_oracle
  --config cuda` is left to CI's `build-linux-cuda` job (no new `allow(dead_code)` or item in the
  diff; a local run would rebuild the dependency graph under `RUSTFLAGS`).
- Test counts are unchanged if the suite stays at the `a69dd07` baseline (lib 713/0/23, all targets
  927/0/64, real-model 35/0 ×2); update `TEST-BASELINES` + `scripts/test-baselines.toml` only if
  they move.

## 5. Scope, memory and follow-ups

- **No new persistent memory, weight plane, format or default.** The only new device behavior uses
  existing buffers; the packed q8_0 KV arm, Metal, CPU, prefill and other models are untouched.
- **Follow-up / open target.** The issue's primary Q8_0 ratio bars (≥1.00× llama, ≥1.03× baseline)
  were **not met**; the landed change is the registered bitwise launch reduction, not parity. The
  remaining fixed-cost levers are D2's per-input positions/cells i32 conversion memo
  ([#1142](https://github.com/yusiwen/minfer/issues/1142): 84 launches/token, ≈ 67 µs/token kernel
  time on both Qwen3 rows), the remaining 28 attention-output `quantize_q8_0_pad40` launches/token,
  and any epilogue-kernel geometry work. Do not re-register this item's bars or call the Q8_0 target
  met until a new window clears it.
- **Lessons:** (1) inside CUDA Graph replay, removing launches buys kernel time, not a per-launch
  host gap: price a launch-reduction ticket from the removed kernels' nsys time, then check the
  wall; (2) the launch model was exact and proved by `expect`, which made the magnitude miss
  diagnosable rather than mysterious; (3) an unchanged `cells` pre-declaration is load-bearing on
  layer 0 only: moving it before the pre-norm would silently return one launch.
