# 235 · #1190 — `Op::FusedQKV` keeps the decode `MmqCache` plane

> **Result**: Qwen2's homogeneous-QKV decode spine (`Op::FusedQKV`) was not in the CUDA backend's
> `MmqCache` preserve set, so the pad40 q8_0 plane its preceding pre-norm (`rms_norm_quant_pad40` /
> the #1189 `add_rms_norm_quant_pad40`) recorded was cleared at every layer and the node's internal
> concat matmul launched a standalone `quantize_q8_0_pad40`. `Op::FusedQKV` now preserves the plane
> (its epilogue — `attn_bias_rope_store` / `attn_bias_rope_store_q8_0` — reads the q|k|v concat
> output and the positions/cells inputs, never the activation plane, so f32/f16 and packed q8_0 KV
> are all safe; the next `Attn`/`KvcacheLoad` node still clears the cache). No kernel, launch site,
> format, op or default changed; the model builders stay untouched (a CUDA-only change stays out of
> the #678 Metal-path trigger list). **Launch census** (nsys node trace, 34 decode forwards):
> Qwen2.5-7B Q8_0 `quantize_q8_0_pad40` **56 → 29 /token** (1,904 → 986; the 27 `FusedQKV` misses
> gone, the 28 pre-existing ffn-down quantizes plus layer 0's `FusedQKV` remain), total launches
> **13,566 → 12,648** (−918); every other family count unchanged. The same change takes
> Qwen2.5-7B Q4_0 **56 → 29/token** (13,566 → 12,648), 7B Q4_K_M **42 → 28** (14,042 → 13,566),
> 14B Q4_K_M **24 → 0** (20,638 → 19,822) and 0.5B Q4_K_M **12 → 0** (9,622 → 9,214). Formal
> clean-window GB10 A/B (7 cells; 5 alternating rounds × 3 reps, f16 KV, `n_ctx 4096`, zero
> optional-plane skips): primary Qwen2.5-7B Q8_0 `tg128` **31.01 → 30.94 tok/s =
> 0.9977× baseline** (non-regression floor ≥ 0.995 **PASS**; 0.9954× llama 31.08 in the
> same window); controls 7B Q4_0 **1.0017×**, 7B Q4_K_M **1.0005×**, 14B Q4_K_M
> **1.0019×**, 0.5B Q4_K_M **1.0070×**, Qwen3-0.6B Q8_0 **1.0019×** (all PASS),
> prefill control Qwen3-0.6B Q8_0 `pp512` **1.0041×** (PASS); e2e gain is below window
> noise as pre-registered — the launch census is the bar. Greedy identities identical on baseline /
> candidate / `MINFER_NO_FUSE_QKV=1` (7B Q8_0 `a1cacc4a…`, 7B Q4_0 `6b88c0a6…`). New test
> `graph::cuda_backend::tests::fused_qkv::fused_qkv_preserves_the_pre_norm_plane` (f32/f16/packed
> q8_0 KV; dropping the node from the preserve set turns it red). One follow-up for the remaining
> layer-0 miss ([#1193](https://github.com/yusiwen/minfer/issues/1193), Qwen2 `cells` precreate,
> Metal-trigger path) and one for the 28 ffn-down quantizes on 7B
> ([#1194](https://github.com/yusiwen/minfer/issues/1194)). **Commit**: PR [#1195](https://github.com/yusiwen/minfer/pull/1195) merged as `ef1a2cdd` (rebase): code + tests `7472c526`, fixture `05cac3b8`, docs `84b2a082` + anchor fix `ef1a2cdd`. **ADR**: none —
> the `MmqCache` and its preserve-set rule already exist; this corrects one node kind's membership.
> **Date**: 2026-12-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) for the censuses, A/B,
> nsys and suites; `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8.93) for the A2000 suite.
> **llama.cpp**: `ca3d5a3e1`. **Issue**:
> [#1190](https://github.com/yusiwen/minfer/issues/1190).

## 1. Background — the Qwen2 homogeneous-QKV spine cleared the plane

[#1189](https://github.com/yusiwen/minfer/issues/1189) (record 234) left one loose end in the
Qwen2.5-7B Q8_0 control: its residual-add fusion only removed the add launch there, because its
homogeneous-QKV spine is `Op::FusedQKV`, which was not in `CudaBackend::execute_node_inner`'s
`MmqCache` preserve set. Every decode layer therefore cleared the plane the pre-norm had just
recorded, and the node's internal concat matmul paid a standalone quantize.

The baseline census (master `c38e52f6` binary `b0a13373…`, 34 decode forwards, node trace) put
Qwen2.5-7B Q8_0 at **13,566 launches** (399/token) with `quantize_q8_0_pad40` **1,904 = 56/token**.
Two sources: **28** `FusedQKV` misses (one per layer) and **28** `ffn_down` misses. 7B's
`n_ff = 18944` exceeds the `FusedFFN` gate (`nf <= 16384`), so its FFN is separate gate/up matmuls
+ standalone `SwiGLU` + down matmul, and the `SwiGLU` node writes no plane (#1194). The baseline
census for the other Qwen2.5 files matches the graph: 7B Q4_0 56/token, 7B Q4_K_M 42 (14
`FusedQKV` + 28 ffn-down), 14B Q4_K_M 24 (24 `FusedQKV`, `FusedFFN` provides the down plane), 0.5B
Q4_K_M 12 (12 `FusedQKV`).

The decode graph dump also showed the one structural limit: the Qwen2 builder creates the shared
`cells` input lazily inside `GraphBuilder::fused_qkv`, so on a homogeneous-first model the build
order at layer 0 is `rms_norm` → `cells` Input (CPU, I32) → `fused_qkv`. That CPU split
boundary's `retire` clears the cache. Layers 1..L-1 have no CPU node between their pre-norm (or
its #1189 `residual_window` `Op::View`) and `FusedQKV`. Layered models (7B/14B Q4_K_M, 0.5B
Q4_K_M) have a mixed layer 0, so the shared `cells` input is already declared before every
`FusedQKV` layer.

## 2. Design and implementation

- **`src/graph/cuda_backend.rs`** — `fused_qkv_keeps_mmq_cache = matches!(&node.op, Op::FusedQKV { .. })`
  joins the clear condition next to `MatMul`/`FusedFFN`/`FusedQkvNorm`/`Op::View`. Its internal
  concat matmul is the unfused chain's single QKV `MatMul` node, so it must hit the plane the
  preceding pre-norm recorded at `in_bufs[0]`. The epilogue reads the q|k|v concat output and the
  positions/cells inputs only, so the preserve is valid for f32/f16 and packed q8_0 KV (unlike
  `FusedQkvNorm`'s concat arm, whose packed-q8_0 branch keeps its pre-#1135 clear only to leave
  that launch stream unchanged). The next node (`Attn`/`KvcacheLoad`) is outside the preserve set
  and clears the cache as before.
- **No builder change**: Qwen2's layer-0 `cells` split therefore remains, and that one standalone
  quantize stays. The precreate fix touches `src/models/qwen2/graph.rs` (Metal-path trigger, #678;
  MacBook unreachable) and is filed as
  [#1193](https://github.com/yusiwen/minfer/issues/1193). No kernel, launch site, format, op id,
  metadata or default change; Metal is untouched (the change is CUDA execution only).
- **`src/graph/cuda_backend/tests/fused_qkv.rs`** — `fused_qkv_preserves_the_pre_norm_plane` builds
  the two-node synthetic decode graph (`rms_norm` → `fused_qkv`, zero biases and position 0 so the
  epilogue leaves the concat output bits unchanged), runs the producer, reads the reference output,
  re-runs the producer, **overwrites the f32 norm output with garbage**, re-runs `FusedQKV`, and
  requires the concat output to be bit-identical to the reference plus the plane entry to still be
  keyed at the norm output pointer. A preserved plane makes the matmul consume the recorded q8
  plane; a cleared cache re-quantizes the garbage and the outputs differ. Covers f32, f16 and
  packed q8_0 KV.

## 3. Launch census — the bar

Node-trace censuses, `bench -p 0 -n 16 -r 1 --n-ctx 4096`, `MINFER_BENCH_WARMUP_MS=0`,
`MINFER_CACHE_TYPE=f16`, 34 decode forwards; baseline = master-tree binary `b0a13373…`, candidate =
this branch's binary `190a1373…`; logs in `~/.cache/minfer/1190/nsys/`:

| model | `FusedQKV` layers | launches baseline → candidate | `quantize_q8_0_pad40` /token | saved /token |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Q8_0 | 28 (layer 0 misses: `cells` split → #1193) | 13,566 → **12,648** | 56 → **29** | **27** |
| Qwen2.5-7B Q4_0 | 28 (layer 0 misses) | 13,566 → **12,648** | 56 → **29** | **27** |
| Qwen2.5-7B Q4_K_M | 14 (layer 0 mixed) | 14,042 → **13,566** | 42 → **28** | **14** |
| Qwen2.5-14B Q4_K_M | 24 (first at layer 1) | 20,638 → **19,822** | 24 → **0** | **24** |
| Qwen2.5-0.5B Q4_K_M | 12 (layer 0 mixed) | 9,622 → **9,214** | 12 → **0** | **12** |

Every other kernel family count is unchanged on every model. On the 7B Q8_0 primary:
`add_rms_norm_quant_pad40` 1,904, `rms_norm_quant_pad40` 34, `swiglu_f32` 952,
`attn_bias_rope_store_f32` 952, `gqa_attn_split_combine` 952, `q8_0_p32_q8_mmvq` 3,842,
`q8_0_q8_mmvq` 952 (both baseline and candidate). Family times: the quantize family falls 123.33 →
80.40 µs/token; the candidate pass ran ~1.7 % slower on the unchanged dominant family
(`q8_0_p32_q8_mmvq` 29,226 → 29,734 µs/token), so single-pass family-time deltas are indicative
only; the launch counts are exact and deterministic. The formal fixture's nsys cases pin both
totals and all eight families.

## 4. Formal GB10 A/B, identity and nsys

Clean window (`~/.cache/minfer/1190/bench-gb10-final/`; page cache dropped, GPU idle; baseline =
master tree binary `b0a13373…` — the #1189 candidate binary, whose `src/crates` tree equals master
`c38e52f6`; candidate = this branch's binary `190a1373…`; 5 alternating rounds × 3 reps, f16 KV,
`n_ctx 4096`, zero optional-plane skips on every cell):

| cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B Q8_0 tg128 (primary) | 31.01 | 30.94 | 0.9977× | 31.08 | 0.9954× |
| Qwen2.5-7B Q4_0 tg128 | 58.02 | 58.12 | 1.0017× | 55.03 | 1.0562× |
| Qwen2.5-7B Q4_K_M tg128 | 55.08 | 55.11 | 1.0005× | 47.61 | 1.1575× |
| Qwen2.5-14B Q4_K_M tg128 | 26.26 | 26.31 | 1.0019× | 24.19 | 1.0878× |
| Qwen2.5-0.5B Q4_K_M tg128 | 428.17 | 431.17 | 1.0070× | 392.92 | 1.0973× |
| Qwen3-0.6B Q8_0 tg128 (unaffected control) | 301.73 | 302.29 | 1.0019× | 290.80 | 1.0395× |
| Qwen3-0.6B Q8_0 pp512 (prefill control) | 29,139.96 | 29,259.86 | 1.0041× | 24,450.82 | 1.1967× |

Bar verdicts: the pre-registered floors are non-regression only. 27 removed kernel launches ≈
35–75 µs/token on a ~32 ms 7B token ≈ 0.1–0.2 %, below the ±0.4–0.5 % window noise; a captured
decode graph pays kernel time, not per-launch host gaps (record 217). Primary 0.9977×
(≥ 0.995 **PASS**); controls 1.0017×, 1.0005×, 1.0019×, 1.0070×,
1.0019× (all ≥ 0.995 **PASS**); prefill control 1.0041× (≥ 0.995 **PASS**); zero
optional-plane skips (73/253/396/3/394/628 admitted on the six decode cells; 253 on the
`pp512` control).

**Greedy identity** (`.../identity/`): Qwen2.5-7B Q8_0 and Qwen2.5-7B Q4_0 (155 prompt tokens,
20 generated tokens) produce identical continuations on baseline, candidate and
`MINFER_NO_FUSE_QKV=1` — sha256 `a1cacc4a…` and `6b88c0a6…` (baseline; the fixture asserts all
three arms).

**nsys decode census** (fixture cases `gb10-1190-7b-q80-{baseline,candidate}`): baseline total
**13,566** (`quantize_q8_0_pad40` 1,904, `add_rms_norm_quant_pad40` 1,904, `rms_norm_quant_pad40`
34, `swiglu_f32` 952, `attn_bias_rope_store_f32` 952, `gqa_attn_split_combine` 952,
`q8_0_p32_q8_mmvq` 3,842, `q8_0_q8_mmvq` 952); candidate **12,648** (`quantize_q8_0_pad40` **986**,
all others identical); `expect=PASS` both.

## 5. Verification — tests, mutations, suites, A2000

- **New test**: `graph::cuda_backend::tests::fused_qkv::fused_qkv_preserves_the_pre_norm_plane`
  **1 passed / 0 failed** on GB10 and on the A2000.
- **Mutation** (`~/.cache/minfer/1190/logs/mutation-m5.log`): dropping `Op::FusedQKV` from the
  preserve set (`fused_qkv_keeps_mmq_cache = false`) turns the test red — **FAILED 0/1** (rc=101),
  `f32 KV: Op::FusedQKV did not preserve the recorded MmqCache plane — 768/768 concat outputs
  differ from the reference`; restore returns **1 passed / 0 failed**, source clean.
- **Suites**: GB10 CUDA `scripts/cuda_test.sh --no-fail-fast` engine lib **742 / 0 / 23**, all
  targets **956 / 0 / 64**; A2000 (nuc11, CUDA 12.8.93, A2000 UUID pinned) engine lib **744 / 0 /
  24**, all targets **958 / 0 / 65**; real-model gates **35 / 0** on both the 0.5B and
  Qwen3-0.6B Q8_0 configs on both boxes; `MINFER_TEST_ISSUE162=1` **5 / 0** and **202 / 202**
  sites (no new launch site); `compute-sanitizer --tool memcheck` on the new test **1 / 0 with 0
  errors**; CPU suites unchanged; non-CUDA `cargo check` (default-features tests,
  `--no-default-features`, `minfer-cli`) green; `rustfmt` 1.97.1 and `git diff --check` clean.
- **Docs**: all doc gates green (links, hashes + selftest, line anchors 0 missing, counts,
  includes, copies, citations, pins 16/16, anchor drift 0 stale, status, baselines + selftest, book
  build/links/coverage, figures `--strict`, ADR, env vars, support matrix, dead code oracle
  cpu/cuda PASS with 0 additions, source layout, `git diff --check`); README figure rendered in
  headless Chromium at 1120 CSS px 2× DPR in light and dark
  (`~/.cache/minfer/1190/svg/{light,dark}.png`).

## 6. README refresh, ledger and scope

Six README decode rows were refreshed from this window (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0,
Qwen2.5-7B Q4_K_M/Q4_0/Q8_0, Qwen2.5-14B Q4_K_M), the SVG regenerated and rendered, and the README
decode paragraph and window list updated (ten GB10 windows). `docs/TEST-BASELINES.md` +
`scripts/test-baselines.toml` moved to 742/956 (GB10) and 744/958 (A2000) with the +1 test.
SUMMARY/index/`CUDA_OPTIMIZATION.md`/`CUDA-DECODE-CAMPAIGN.md` landed rows; `CUDA-BACKEND-DESIGN.md`
§4.4 gained the preserve-set rule and paragraph; shifted anchors were repointed, and walkthrough
verification pins moved to the merged code commit. The #1157 branch record was renumbered 235 → 236 (branch
`fix/1157-c4-pre-divergence`, record 236) before this record took 235.

## 7. Follow-ups and lessons

- **#1193** — Qwen2 decode's shared `cells` input is created lazily inside `fused_qkv`, so layer 0
  of a homogeneous-first model (`7B Q8_0`, `7B Q4_0`) still has a CPU split between its pre-norm
  and `FusedQKV`; its one standalone quantize stays (29 vs 28/token). The fix mirrors Qwen3's
  `precreate_cells_input` (#1135) but touches `src/models/qwen2/graph.rs`, the #678 Metal-path
  trigger list, with the MacBook unreachable (same blocker as #1157 / #1179).
- **#1194** — 7B's unfused FFN (`n_ff = 18944` > `FusedFFN`'s 16384 gate) pays a standalone
  `SwiGLU` + `ffn_down` quantize per layer (28/token); a decode two-input SwiGLU-quant producer
  would take `quantize_q8_0_pad40` 29 → 1 (layer 0's `FusedQKV` being #1193).
- #1135/#1142 remain open for the Qwen3 Q8_0 gap; #1151's `od = 1024` residual, #1170 (A2000 7B
  prefill), #1153/#856 (Metal), #1112 (TMA prefill) are unchanged.
- **Lesson (census vs e2e)**: for launch-consolidation work on 7B-class models the e2e delta is
  below window noise. Pre-register the launch census as the primary bar (with exact expected
  counts) and the e2e cells as non-regression floors. Measure the baseline census before fixing
  the numbers: #1190's issue text assumed the whole `quantize_q8_0_pad40` family was the
  `FusedQKV` misses (28/token); the baseline census showed 56/token, 28 of them a second,
  unrelated source (#1194).
- **Lesson (graph shape)**: a preserve-set membership is not enough if a lazily created CPU input
  sits between the producer and the node; check the built graph's node order around the producer
  (the decode-graph JSON dump makes this a one-minute check).
