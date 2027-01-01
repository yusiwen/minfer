# 236 · #1194 — the decode unfused-FFN SwiGLU producer writes the pad40 plane

> **Result**: Qwen2.5-7B's `n_ff = 18944` exceeds the `FusedFFN` gate (`nf <= 16384`), so its
> decode FFN runs separate `ffn_gate` / `ffn_up` matmuls, a standalone two-input `Op::SwiGLU`
> (`swiglu_f32`), then the `ffn_down` matmul. The `SwiGLU` node wrote no pad40 plane and the
> `ffn_down` matmul missed the `MmqCache`, launching a standalone `quantize_q8_0_pad40` every
> layer (28/token). The decode (`rows == 1`, `dim % 32 == 0`) unfused arm now runs one
> `swiglu_f32_quant_pad40` launch that writes `dst = silu(gate) * up` **and** its pad40 q8_0 plane,
> recording the plane against `dst`; the following `MatMul` (in the `MmqCache` preserve set) hits
> it. No model-builder or fusion-pass change, no `FusedFFN`/Qwen3/Metal change, no new op, format or
> default; the new launch site is `swiglu_f32_quant_pad40` (202 → 203 sites). **Launch census**
> (nsys node trace, 34 decode forwards): Qwen2.5-7B Q8_0 `quantize_q8_0_pad40` **29 → 1 /token**
> (986 → 34; the 28 ffn-down quantizes gone, layer 0's `FusedQKV` miss is
> [#1193](https://github.com/yusiwen/minfer/issues/1193)), `swiglu_f32` 952 → 0 replaced one-for-one
> by the new fused producer 952 (28/token), total launches **12,648 → 11,696** (−952 = −28/token);
> every other family count unchanged. The same change takes 7B Q4_0 **29 → 1/token** (12,648 →
> 11,696), 7B Q4_K_M **28 → 0/token** (13,566 → 12,614); the FusedFFN controls 14B Q4_K_M (19,822)
> and 0.5B Q4_K_M (9,214) are unchanged. Formal clean-window GB10 A/B (7 cells; 5 alternating
> rounds × 3 reps, f16 KV, `n_ctx 4096`, zero optional-plane skips): primary Qwen2.5-7B Q8_0
> `tg128` **30.93 → 31.16 tok/s = 1.0074× baseline** (non-regression floor ≥ 0.995
> **PASS**; 1.0055× llama 30.99 in the same window); controls 7B Q4_0 **1.0050×**,
> 7B Q4_K_M **1.0069×**, 14B Q4_K_M **0.9989×**, 0.5B Q4_K_M **1.0018×**,
> Qwen3-0.6B Q8_0 **0.9999×** (all PASS), prefill control Qwen3-0.6B Q8_0 `pp512`
> **1.0057×** (PASS); e2e gain is below window noise as pre-registered — the launch census
> is the bar. Greedy identities identical on baseline / candidate / `MINFER_NO_DECODE_A_FUSE=1`
> (7B Q8_0 `a1cacc4a…`, 7B Q4_0 `6b88c0a6…`). New tests
> `cuda::d35_probe_tests::cuda_swiglu_f32_quant_pad40_fused_bitwise` (10 hidden dims incl. 7B
> `nf = 18944`, f32/q8/MMVQ bits, no-quant fallback) and
> `graph::cuda_backend::tests::swiglu_quant::decode_swiglu_quant_producer_matches_unfused_and_preserves_plane`
> (unfused parity, plane record, overwrite probe + cleared-cache negative control); mutations
> M1–M3 red. **Commit**: PR [#1198](https://github.com/yusiwen/minfer/pull/1198) merged as `d328fb39` (rebase): code + tests `40621e8d`, fixture `cefbbbde`, docs `d328fb39`. **ADR**: none — the `MmqCache` and its pad40 producers already
> exist (D3-5 1a, #1185/#1189/#1190); this adds the two-input unfused-FFN SwiGLU producer to the
> same mechanism, with no format, op, default or capability change. **Date**: 2026-12-30. **Box**:
> `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) for the censuses, A/B, nsys and suites;
> `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8.93) for the A2000 suite. **llama.cpp**:
> `ca3d5a3e1`. **Issue**: [#1194](https://github.com/yusiwen/minfer/issues/1194).

## 1. Background — the 7B unfused FFN paid a quantize per layer

[#1190](https://github.com/yusiwen/minfer/issues/1190) (record 235) left the 7B files' census at
`quantize_q8_0_pad40` 986 = 29/token on Qwen2.5-7B Q8_0/Q4_0: 28 of them are the `ffn_down`
standalone quantizes, one is layer 0's `FusedQKV` miss (#1193). The reason is structural: the
Qwen2 builder's `FusedFFN` gate (`nt == 1`, GPU layers, `fuse_ffn`, `gu_concat_available` and
`nf <= 16384`) excludes the 7B middle dimension (`n_ff = 18944`). A gate/up concat matmul at
`od = 37888` measured slower on the 7B decode, so the FFN stays `ffn_gate` MatMul → `ffn_up`
MatMul → `Silu` + `Mul` (folded by the `FusionPass` into one two-input `Op::SwiGLU`) →
`ffn_down` MatMul.

The decode graph dump (`minfer --no-template --dump-graph-json`, 372 nodes, decode) shows the
per-layer shape: `add_rms_norm` (the #1189 two-input norm) → `matmul ...ffn_gate.weight` →
`matmul ...ffn_up.weight` → `swiglu` (`[18944, 1, 1, 1]`, sources gate/up) → `matmul
...ffn_down.weight`. The `SwiGLU` node's CUDA arm had only the prefill producer (`swiglu_quant*`
for MMQ GEMMs, gated `rows >= 16`) and the plain `swiglu_f32` fallback, so the decode `ffn_down`
matmul always missed the `MmqCache` and quantized its activation from scratch. That is the
two-input analogue of the in-place `swiglu_quant_pad40` the `FusedFFN` path already had (D3-5 1a).

Two facts made this a small, self-contained change. The `Op::SwiGLU` node's own cache clear
already runs **before** it executes (it is not in the preserve set), so the producer only has to
record the plane after writing it. The following `MatMul` is in the preserve set, so the entry
survives to its `decode_quantize_native` consult. No `MmqCache` preserve-set edit is needed.

## 2. Design and implementation

- **`src/cuda/kernels/ops_elementwise.cu`** — new `swiglu_f32_quant_pad40` + `launch_swiglu_f32_quant_pad40`
  (launch site `launch:swiglu_f32_quant_pad40`, 202 → 203 sites): the two-input
  `dst[tid] = (g / (1.0f + expf(-g))) * up[tid]` body verbatim from `swiglu_f32`, a
  `__syncthreads()`, then the same 8-blocks-per-256-thread-block epilogue as
  `swiglu_quant_pad40` (`quantize_pad40_block` verbatim). Requires the 256-thread geometry and
  `n % 32 == 0`.
- **`src/cuda/methods/gpu_act.rs`** — `CudaState::swiglu_f32_quant_on_gpu(gate, up, dst, n)`:
  grows the decode q8 scratch, launches the producer, and records the native pad40 plane against
  `dst` (`record_mmq_cache_native(dst, 1, n, q8)`). Mirrors `rms_norm_quant_on_gpu` /
  `swiglu_quant_off_on_gpu`.
- **`src/graph/cuda_backend.rs`** — in the `Op::SwiGLU` arm, after the prefill producer branches and
  before `swiglu_f32`: decode (`rows == 1 && dim > 0 && dim % 32 == 0 &&
  !MINFER_NO_DECODE_A_FUSE`) calls `swiglu_f32_quant_on_gpu(gate, up, dst, dim)`. On any other
  shape, or with the opt-out, the shipped `swiglu_f32` fallback runs and no plane is recorded (the
  node's cache clear stands). `Op::SwiGLU` is deliberately **not** added to the preserve set — see
  §1.
- **`src/cuda/issue162_tests/sites.rs`** + **`tests/fixtures/cuda_launch_sites.tsv`** — the new
  site is driven by the union test and the fixture is regenerated (203 sites; the shifted
  `ops_elementwise.cu` rows follow).
- **Tests** — `src/cuda/d35_probe_tests.rs::cuda_swiglu_f32_quant_pad40_fused_bitwise`: 10 hidden
  dims (64, 96, 512, 896, 1024, 1536, 2048, 3584, 4096, 18944) comparing the fused producer against
  `swiglu_f32` + `launch_quantize_q8_0_pad40`: f32 bits, pad40 q8 scale/payload/sum, following
  `q8_0_decode_mmvq` output bits, the recorded-plane assertion, and the no-quant fallback (same f32
  bits, no plane, the matmul's standalone quantize reproduces the same bytes/result).
  `src/graph/cuda_backend/tests/swiglu_quant.rs::decode_swiglu_quant_producer_matches_unfused_and_preserves_plane`:
  synthetic decode graph `SwiGLU → Q8_0 MatMul`; unfused arm (`no_decode_a_fuse`) reference, fused
  arm parity + plane record, garbage-overwrite probe, and a cleared-cache negative control proving
  the probe is not vacuous.
- **No builder / fusion / kernel-gate change**: `src/models/**`, the `FusedFFN` `nf <= 16384` gate,
  the `FusedQkvNorm`/Qwen3 paths and Metal are untouched; the change is CUDA-backend only
  (`metal=false`).

## 3. Launch census — the bar

Node-trace censuses, `bench -p 0 -n 16 -r 1 --n-ctx 4096`, `MINFER_BENCH_WARMUP_MS=0`,
`MINFER_CACHE_TYPE=f16`, 34 decode forwards; baseline = master-tree binary `cfc4779f…`,
candidate = this branch's binary `4fc01b99…`; logs in `~/.cache/minfer/1194/nsys/` (fixture also
pins the 14B and 0.5B controls):

| model | `ffn_down` weight | launches baseline → candidate | `quantize_q8_0_pad40` /token | saved /token |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Q8_0 | Q8_0 (`q8_0_p32`/`q8_0` MMVQ) | 12,648 → **11,696** | 29 → **1** | **28** |
| Qwen2.5-7B Q4_0 | Q4_0 (`q4_0` MMVQ) | 12,648 → **11,696** | 29 → **1** | **28** |
| Qwen2.5-7B Q4_K_M | Q6_K (`q6_k` DPL) | 13,566 → **12,614** | 28 → **0** | **28** |
| Qwen2.5-14B Q4_K_M | FusedFFN control | 19,822 → **19,822** | 0 → 0 | 0 |
| Qwen2.5-0.5B Q4_K_M | FusedFFN control | 9,214 → **9,214** | 0 → 0 | 0 |

Every other kernel family count is unchanged on every model. On the 7B Q8_0 primary:
`swiglu_f32` 952 → 0, `swiglu_f32_quant_pad40` 0 → 952, `add_rms_norm_quant_pad40` 1,904,
`rms_norm_quant_pad40` 34, `attn_bias_rope_store_f32` 952, `gqa_attn_split_combine` 952,
`q8_0_p32_q8_mmvq` 3,842, `q8_0_q8_mmvq` 952; on 7B Q4_0 `q4_0_q8_mmvq` 4,760; on 7B Q4_K_M
`q4_k_q8_mmvq_v2_dpl` 4,760, `q6_k_q8_mmvq_v2_dpl` 986. The formal fixture's nsys cases pin the
totals and the listed families for all five models (baseline and candidate).

## 4. Formal GB10 A/B, identity and nsys

Clean window (`~/.cache/minfer/1194/bench-gb10-final/`; page cache dropped, GPU idle; baseline =
master `6dacaf16` binary `cfc4779f…`; candidate = this branch's binary `4fc01b99…`; 5
alternating rounds × 3 reps, f16 KV, `n_ctx 4096`, zero optional-plane skips on every cell):

| cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B Q8_0 tg128 (primary) | 30.93 | 31.16 | 1.0074× | 30.99 | 1.0055× |
| Qwen2.5-7B Q4_0 tg128 | 58.06 | 58.35 | 1.0050× | 54.93 | 1.0622× |
| Qwen2.5-7B Q4_K_M tg128 | 54.96 | 55.34 | 1.0069× | 47.45 | 1.1663× |
| Qwen2.5-14B Q4_K_M tg128 | 26.33 | 26.30 | 0.9989× | 24.03 | 1.0944× |
| Qwen2.5-0.5B Q4_K_M tg128 | 429.93 | 430.72 | 1.0018× | 391.92 | 1.0990× |
| Qwen3-0.6B Q8_0 tg128 (unaffected control) | 301.80 | 301.77 | 0.9999× | 288.73 | 1.0452× |
| Qwen3-0.6B Q8_0 pp512 (prefill control) | 28,901.12 | 29,065.24 | 1.0057× | 24,610.73 | 1.1810× |

Bar verdicts: the pre-registered floors are non-regression only. 28 removed kernel launches ≈
60 µs/token on a ~32 ms 7B token ≈ 0.2 %, below the ±0.4–0.5 % window noise; a captured decode
graph pays kernel time, not per-launch host gaps (record 217). Primary 1.0074×
(≥ 0.995 **PASS**); controls 1.0050×, 1.0069×, 0.9989×, 1.0018×,
0.9999× (all ≥ 0.995 **PASS**); prefill control 1.0057× (≥ 0.995 **PASS**); zero
optional-plane skips (73/253/396/3/394/628 admitted on the six decode cells; 253 on the `pp512` control).

**Greedy identity** (`.../identity/`): Qwen2.5-7B Q8_0 and Qwen2.5-7B Q4_0 (155 prompt tokens,
20 generated tokens) produce identical continuations on baseline, candidate and
`MINFER_NO_DECODE_A_FUSE=1` — sha256 `a1cacc4a…` and `6b88c0a6…` (baseline; the fixture
asserts all three arms).

**nsys decode censuses** (fixture cases `gb10-1194-*`): see the §3 table; `expect=PASS` on all ten
cases (baseline and candidate for 7B Q8_0, 7B Q4_0, 7B Q4_K_M, 14B Q4_K_M and 0.5B Q4_K_M).

## 5. Verification — tests, mutations, suites, A2000

- **New tests**: `cuda::d35_probe_tests::cuda_swiglu_f32_quant_pad40_fused_bitwise` and
  `graph::cuda_backend::tests::swiglu_quant::decode_swiglu_quant_producer_matches_unfused_and_preserves_plane`
  **1 passed / 0 failed** each on GB10 and on the A2000.
- **Mutations** (`~/.cache/minfer/1194/logs/mutations.log`): M1 disables the decode arm
  (`rows == 1` → `rows == 0`) → the graph gate fails; M2 makes the kernel epilogue quantize the
  gate input instead of `dst` → both gates fail (q8 bytes / probe output differ); M3 drops the SiLU
  from the kernel body → the probe gate fails; restore turns both gates green, source clean.
- **Suites**: GB10 CUDA `scripts/cuda_test.sh --no-fail-fast` engine lib **744 / 0 / 23**,
  all targets **958 / 0 / 64**; A2000 (nuc11, CUDA 12.8.93, A2000 UUID pinned) engine lib
  **746 / 0 / 24**, all targets **960 / 0 / 65**; real-model gates **35 / 0** on
  both the 0.5B and Qwen3-0.6B Q8_0 configs on both boxes; on GB10 `MINFER_TEST_ISSUE162=1` **5 / 0**
  and **203 / 203** sites (the new launch site included), and `compute-sanitizer --tool memcheck`
  on the two new tests (1 / 0 each) **2 / 0** with 0 errors; CPU suites unchanged; non-CUDA `cargo check`
  (default-features tests, `--no-default-features`, `minfer-cli`) green; `rustfmt` 1.97.1 and
  `git diff --check` clean.
- **Docs**: all doc gates green (links, hashes + selftest, line anchors 0 missing, counts,
  includes, copies, citations, pins 16/16, anchor drift 0 stale, status, baselines + selftest, book
  build/links/coverage, figures `--strict`, ADR, env vars, support matrix, dead code oracle
  cpu/cuda PASS with 0 additions, source layout, `git diff --check`); README figure rendered in
  headless Chromium at 1120 CSS px 2× DPR in light and dark
  (`~/.cache/minfer/1194/svg/{light,dark}.png`).

## 6. README refresh, ledger and scope

Six README decode rows were refreshed from this window (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0,
Qwen2.5-7B Q4_K_M/Q4_0/Q8_0, Qwen2.5-14B Q4_K_M), the SVG regenerated and rendered, and the README
decode paragraph and window list updated (eleven GB10 windows). `docs/TEST-BASELINES.md` +
`scripts/test-baselines.toml` moved to 744/958 (GB10) and 746/960 (A2000) with the +2 tests and
the 203-site count. SUMMARY/index/`CUDA_OPTIMIZATION.md`/`CUDA-DECODE-CAMPAIGN.md` landed rows;
`CUDA-BACKEND-DESIGN.md` §4.4 gained the producer paragraph and dispatch table;
`COMPUTE-GRAPH-DESIGN.md` gained the CUDA tables; walkthrough 15 and the verification pins moved
to the merged code commit. The #1157 branch record was renumbered 236 → 237 (branch
`fix/1157-c4-pre-divergence`, record 237) before this record took 236.

## 7. Follow-ups and lessons

- **#1193** — Qwen2 decode's shared `cells` input is created lazily inside `fused_qkv`, so layer 0 of
  a homogeneous-first model still has a CPU split between its pre-norm and `FusedQKV`; its one
  standalone quantize stays (1/token after #1194). The fix touches `src/models/qwen2/graph.rs`, the
  #678 Metal-path trigger list, with the MacBook unreachable (same blocker as #1157 / #1179).
- **#1135/#1142** remain open for the Qwen3 Q8_0 gap; #1151's `od = 1024` residual, #1170 (A2000 7B
  prefill), #1153/#856 (Metal), #1112 (TMA prefill) are unchanged.
- **Lesson (the producer needs no preserve-set entry when the node is already the window reset)**:
  #1189/#1190/#1135 all had to add a node to the preserve set because the fused node *sat between*
  the producer and its matmul consumer. An unfused `Op::SwiGLU` that itself becomes the producer
  runs its own clear first and records afterwards, so the entry naturally survives across the
  following `MatMul`. Check the built graph's node order before touching the preserve set.
- **Lesson (where the launch-count lever was)**: after #1190 the only launch families left on the
  7B decode census were the FFN's own `swiglu_f32` + the `ffn_down` quantize. The same "give the
  producer the pad40 epilogue and record it" pattern closed the last standalone quantize of the
  policy's decode path (leaving only #1193's layer-0 split).
