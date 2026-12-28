# 219 · #1110 — Q5_K decode v1/v2 shape table (7B Q5_K_M crosses parity)

> **Result**: **Result**: Qwen2.5-7B Q5_K_M `tg128` **40.2 → 43.8 tok/s** = **1.0896×** the registered baseline and **1.0242×** same-window llama.cpp (42.8) — clearing the pre-registered **≥ 1.05× baseline** and **≥ 1.00× llama** bars, crossing parity. The 34-forward `nsys --cuda-graph-trace=node` decomposition puts the q5_K decode time at **19,522 → 17,196 µs/forward (1.135×)**; in the formal window the v1 kernel wins at every shape with `id <= 8192` (per launch **1.05–1.17×** on 7B, **1.17–1.30×** on Qwen3) and the 7B homogeneous-layer `ffn_down` (`id = 18944`) stays on v2 unchanged (1.001×). Qwen3-0.6B Q5_K_M `tg128` **297.0 → 337.5 tok/s = 1.1362× baseline** (secondary ≥ 1.05 PASS; 0.9697× llama). 14B Q5_K_M generalization control **20.3 → 21.0 = 1.0345×**; prefill control 0.9947×; controls 0.9998–1.0006×; identity identical. **10/10 bars pass**, `--strict-bars` exit 0. Correctness is an accumulation-order tolerance class: kernel-level v1-vs-v2 max|Δ| **1.3–2.1e-7** relative; 128-step real-model dumps show 7B Q5_K_M greedy identical (128/128 argmax, max|Δlogit| 0.5501) and Qwen3-0.6B Q5_K_M flipping a near-tie at position 160 (margins 0.0696 / 0.0139 against a 0.3245 local Δ; pre-divergence max|Δlogit| 0.5570). CUDA (Compute Unified Device Architecture) suite: 3 new gates, lib **723/0/23** (all targets **937/0/64**), A2000 **725/0/24** / **939/0/65**, sanitizer 0 errors, issue162 5/0 and 190/190 launch sites.
> **Bar** (pre-registered 2026-12-28 in `scripts/bench_cells/1110-gb10.toml` at commit `1795926` and amended at `72714f6` to add the 14B Q5_K_M control, both before the formal candidate A/B; also on issue #1110): primary Qwen2.5-7B Q5_K_M `tg128` candidate/baseline **≥ 1.05** AND candidate/llama **≥ 1.00**; secondary Qwen3-0.6B Q5_K_M `tg128` candidate/baseline **≥ 1.05**; controls Qwen2.5-7B/14B/0.5B Q4_K_M, Qwen3 Q6_K, Qwen3 Q8_0, Qwen2.5-7B Q5_K_M `pp2048` and the Qwen2.5-14B Q5_K_M generalization control candidate/baseline **≥ 0.99**; greedy identity (134-token prompt × 20 tokens) on Qwen3 Q4_K_M/Q6_K/Q8_0 and Qwen2.5-7B Q4_K_M; nsys v1/v2 launch split (7B 4,284 v1 + 476 v2; Qwen3 3,808 v1 + 0 v2; 14B 5,712 v1 + 816 v2; totals unchanged) — **10/10 bars pass, 0 identity failures, 0 nsys expectation failures, 0 command/provenance failures**, `--strict-bars` exit 0.
> **Commit**: candidate `3df9f12` (binary `2dea89ed…`); fixture `1795926` / `72714f6`. **Base**: post-#1142 master `da779c4` (binary `d548ecb2…`). **llama.cpp**: `ca3d5a3e1` (`ba18aeb9…`). **Date**: 2026-12-28. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.07, Rust 1.100.1). **Issue**: [#1110](https://github.com/yusiwen/minfer/issues/1110).

## 1. Background — what 7B Q5_K_M actually runs

Qwen2.5-7B Q5_K_M was the one 7B row below llama.cpp in README Performance (39.7 tok/s, 0.951×,
record 216). The #1107 decode gates had already admitted its small q5_K projections to MMVQ; what
remained was the v2 kernel the `id % 256 == 0` gate selected for every q5_K shape. Two facts from
the GGUF show why the earlier shape picture was incomplete:

- **The file is mixed-layer.** 14 of the 28 layers carry Q5_K `attn_v`/`ffn_down`; the other 14 carry
  Q6_K. So q5_K and q6_K both run every token (q6_K 29 launches/token).
- **Fusion changes the launched shapes.** In the 14 homogeneous layers fused QKV runs one
  `(od=4608, id=3584)` q5_K launch; in the mixed layers `attn_q` (3584×3584) and `attn_k` (3584×512)
  run separately. The 14 homogeneous `ffn_down` tensors run `(od=3584, id=18944)`, while
  `ffn_gate`/`ffn_up` stay unfused at `od=18944`. The 34-forward node trace therefore shows **140
  q5_K launches/token**: `(512,3584)×14`, `(4608,3584)×14`, `(3584,3584)×42`, `(18944,3584)×56`,
  `(3584,18944)×14`.

Qwen3-0.6B Q5_K_M is mixed the same way; its 112 q5_K launches/token are `(1024,1024)×14`,
`(1024,2048)×28`, `(1024,3072)×14`, `(2048,1024)×14`, `(4096,1024)×14`, `(6144,1024)×28` (fused
qkv 2048+1024+1024 and fused gate+up 3072+3072). All its q5_K `id` values are ≤ 3072.

`MINFER_MMVQ_V1=1` is a clean q5_K switch on these files: the q6_K dense split-plane path returns
before consulting `mmvq_v2`, and the trace's q6_K kernel names/times are unchanged. The probe measured
per-launch µs, v2 → v1: 7B `id=3584` shapes **1.07–1.17×** faster on v1, Qwen3 `id=1024–3072`
**1.16–1.34×**, but the 7B `ffn_down` shape (`id=18944`) **1.9 % faster on v2** — where v2 has
`npair = 296` units and fills the 256-thread block, while at `id ≤ 8192` its `npair = id/64 ≤ 128`
leaves at least half the block idle (at id 3584: 56 active lanes vs v1's 112; at id 1024: 16 vs 32).

## 2. Design and implementation

- **One Q5_K-only shape table.** `dispatch.rs` adds `Q5K_V1_MAX_ID = 8192` and the pure
  `CudaState::q5k_decode_uses_v1(id) = id % 256 != 0 || id <= 8192` (partial tails already require
  v1 for the tail-masked super-block loop). `mmvq.rs` adds `q5k_use_v2(id) = mmvq_v2(id) &&
  !q5k_decode_uses_v1(id)` and both q5_K decode wrappers — `q5_k_decode_mmvq` (`nt == 1`) and
  `q5_k_decode_mmvq_multi` (`nt 2..=8`) — call it. Routing both keeps single-token and
  multi-token/spec-verify bitwise-equal on every shape.
- **Nothing else moves.** q4_K/q6_K still call the shared `mmvq_v2` (now `pub(crate)` for the test
  guard), `MINFER_MMVQ_V1=1` still forces v1, and there is no new kernel, launcher, launch site, op,
  plane, default or environment variable. `q5_k_q8_mmvq` and `q5_k_q8_mmvq_v2` are unchanged
  (`tests/fixtures/cuda_launch_sites.tsv` 190/190).
- **Test seam.** A `#[cfg(test)]` `Q5K_KERNEL_FORCE` atomic (0 = shape table, 1 = force v1, 2 = force
  v2 for full-superblock ids) lets the differentials run both kernels in one process on the same
  registered weights; `#[cfg(test)]` keeps it out of production builds.

## 3. Why 7B reaches parity

The shape table leaves the `id = 18944` `ffn_down` launches on v2 (14/token; the probe measured v2
1.9 % faster there and the formal window's traces show 218.07 vs 217.83 µs, unchanged within noise)
and moves the other **126 of 140** q5_K launches/token to v1. The formal window's node trace puts the
7B q5_K family at **19,522 → 17,196 µs/forward (1.135×)**; per launch (v2 → v1, µs):

| model | (od, id) | ×/fwd | v2 µs | v1 µs | v2/v1 |
|---|---|---:|---:|---:|---:|
| 7B Q5_K_M | (512,3584) | 14 | 7.72 | 7.39 | 1.045× |
| 7B Q5_K_M | (3584,3584) | 42 | 46.92 | 40.57 | 1.157× |
| 7B Q5_K_M | (4608,3584) | 14 | 59.35 | 51.14 | 1.161× |
| 7B Q5_K_M | (18944,3584) | 56 | 242.14 | 207.55 | 1.167× |
| 7B Q5_K_M | (3584,18944) | 14 | 218.07 | 217.83 | 1.001× (v2 kept) |
| Qwen3 Q5_K_M | (1024,1024) | 14 | 7.15 | 5.50 | 1.299× |
| Qwen3 Q5_K_M | (1024,2048) | 28 | 10.19 | 7.97 | 1.278× |
| Qwen3 Q5_K_M | (1024,3072) | 14 | 13.03 | 11.14 | 1.169× |
| Qwen3 Q5_K_M | (2048,1024) | 14 | 12.15 | 9.55 | 1.273× |
| Qwen3 Q5_K_M | (4096,1024) | 14 | 22.22 | 17.08 | 1.301× |
| Qwen3 Q5_K_M | (6144,1024) | 28 | 32.49 | 25.33 | 1.283× |
| 14B Q5_K_M | (1024,5120) | 24 | 19.90 | 18.76 | 1.061× |
| 14B Q5_K_M | (5120,5120) | 72 | 91.07 | 85.14 | 1.070× |
| 14B Q5_K_M | (5120,13824) | 24 | 229.89 | 231.82 | 0.992× (v2 kept; noise) |
| 14B Q5_K_M | (7168,5120) | 24 | 127.24 | 120.95 | 1.052× |
| 14B Q5_K_M | (27648,5120) | 48 | 481.75 | 456.95 | 1.054× |

Qwen3-0.6B Q5_K_M's q5_K family falls **1,959 → 1,538 µs/forward (1.273×)**; 14B Q5_K_M's
**38,730 → 36,980 µs/forward (1.047×)**. The 14B end-to-end +3.45 % is consistent with that: the
q5_K saving is 1,749 µs of a ~49 ms forward. The small 7B `(512,3584)` shape gains least (4.5 %)
because launch latency is a larger share there; launch counts are unchanged everywhere.

## 4. Verification

### 4.1 New gates

`graph::cuda_backend::tests::q5k_decode` — **3 tests**, all `#[cfg(feature = "cuda")]`, plus updates
to two existing gates:

- `cuda_q5k_decode_shape_table` (pure): pins `Q5K_V1_MAX_ID = 8192`, every real 7B/Qwen3 shape, the
  `8192`/`8448` threshold edge and partial tails both sides; also pins that the shared q4_K/q6_K
  `mmvq_v2` gate still selects v2 at id 3584/18944 and rejects the 3104 partial tail.
- `cuda_q5k_decode_v1_v2_kernel_tolerance`: runs forced v1 and v2 on the same registered weight and
  activation row at nine real 7B/Qwen3 shapes. The outputs differ (the kernels are not bitwise) and
  stay within `scale * 1e-5`; measured **1.3–2.1e-7** relative (dp4a is integer-exact; only the
  float reduction order differs).
- `cuda_q5k_decode_real_model_tolerance`: Qwen3-0.6B Q5_K_M, f16 KV, prefill (`nt > 8`) + 8 greedy
  decode steps. Default selector == forced v1 **bitwise** (all Qwen3 q5_K ids are ≤ 8192); forced v2
  (the baseline kernels) has max|Δlogit| **0.4095** at step 1 with greedy **8/8** and identical
  prefill logits.
- `cuda_q5k_decode_mmvq_parity` now runs `id = 2176` (partial tail → v1), `2560` (full super-block at
  the threshold → v1) and `8448` (above it → v2) against the f64 reference.
- `cuda_multi_token_matmul_bitwise`: q5_K cases now cover v1 full `(8192,3072)`, v1 tail
  `(8192,3104)` and v2 `(3584,18944)`; all three assert `nt ∈ {3,5,8}` equals the `nt = 1` calls
  bitwise. `cuda_decode_mmvq_shape_gates` pins the new constant.

On GB10, `q5k_decode` is **4/0** (3 new + parity), `cuda_multi_token_matmul_bitwise` **1/0** and the
gate/table gates **1/0 + 1/0**; the A2000 run repeats 4/0, 1/0, 1/0, 1/0, 1/0. Full gate totals are in
§4.3; the v1/v2 differentials report 1.34–2.08e-7 relative on GB10 and 1.29–2.08e-7 on A2000 (every
shape has differing rows), and the real-model gate reports max|Δlogit| 0.4095 on GB10 / 0.3539 on
A2000 with default == forced-v1 bitwise.

### 4.2 Mutation evidence (each mutation reverted after the run)

Each mutation was applied alone, re-run through the named filter (`cargo test --release --features
cuda --lib -- --test-threads=1 <filter>`), then reverted (`git diff` clean). `rc` is the test
command's exit code.

| mutation | file | filter | result | caught by |
|---|---|---|---|---|
| M1 `Q5K_V1_MAX_ID` 8192 → 0 (all full super-blocks v2) | `dispatch.rs` | `q5k_decode` | **FAILED, rc 101** — 2 failed / 2 passed | `cuda_q5k_decode_shape_table`; `cuda_q5k_decode_real_model_tolerance` (default vs forced v1 not bitwise) |
| M2 `q5k_decode_uses_v1` returns `true` always (threshold ignored) | `dispatch.rs` | `q5k_decode` | **FAILED, rc 101** — 1 failed / 3 passed | `cuda_q5k_decode_shape_table` (id 18944 / 8448 must be v2) |
| M3 q5_K threshold folded into the shared `mmvq_v2` (q4_K/q6_K also v1 at id ≤ 8192) | `mmvq.rs` | `q5k_decode` | **FAILED, rc 101** — 1 failed / 3 passed | `cuda_q5k_decode_shape_table` (`mmvq_v2(3584)` must stay true) |
| M4 `q5k_use_v2` ignores the selector (q5_K stays v2) | `mmvq.rs` | `q5k_decode` | **FAILED, rc 101** — 1 failed / 3 passed | `cuda_q5k_decode_real_model_tolerance` (default vs forced v1 bitwise) |
| M5 multi-token q5_K reverts to `mmvq_v2` while `nt == 1` uses the table | `mmvq.rs` | `cuda_multi_token_matmul_bitwise` | **FAILED, rc 101** — 1 failed / 0 passed | `cuda_multi_token_matmul_bitwise` (`q5k_v1_full` nt=3 vs three nt=1) |
| M6 threshold edge `<=` → `<` (8192 boundary) | `dispatch.rs` | `q5k_decode` | **FAILED, rc 101** — 1 failed / 3 passed | `cuda_q5k_decode_shape_table` ((3584,8192) must be v1) |



### 4.3 Full gates

### 4.3 Full gates

| gate | GB10 (`dgxspark`) | RTX A2000 12 GB (`nuc11`, CUDA 12.8, Rust 1.97.1) |
|---|---|---|
| `scripts/cuda_test.sh --no-fail-fast` | **937 / 0 / 64** all targets; engine lib **723 / 0 / 23** (CLI bin 168/0/35, integration 46/0/6) | **939 / 0 / 65** all targets; engine lib **725 / 0 / 24** (CLI bin 168/0/35, integration 46/0/6) |
| targeted `q5k_decode` / multi bitwise / shape gates / small-id table / parity | 4/0, 1/0, 1/0, 1/0, 1/0 | 4/0, 1/0, 1/0, 1/0, 1/0 |
| `FEATURES=cuda scripts/real_model_gates.sh` (0.5B and Qwen3-0.6B Q8_0 configs) | **35 / 0** each (107.84 s / 133.81 s) | not re-run (unchanged set; GB10 measured) |
| compute-sanitizer memcheck on both device gates | **1/0 + 1/0, 0 errors** | **1/0 + 1/0, 0 errors** |
| `MINFER_TEST_ISSUE162=1 scripts/cuda_test.sh issue162` | **5 / 0**, 190/190 launch sites (`check_cuda_launch_returns.py --check-fixture` exit 0) | **5 / 0**, 190/190 |
| A2000 smoke — Qwen3-0.6B Q5_K_M `tg128`, f16 KV, 5 alternating rounds | — | base 225.53 → **234.16 tok/s (+3.83 %)**, paired 5/0, zero plane skips |
| docs gates | all green: `check_docs_links`, `check_doc_line_anchors`, `check_doc_pins`, `check_anchor_drift origin/master`, `check_doc_hashes`, `check_doc_includes`, `check_doc_counts`, `check_doc_code_copies`, `check_doc_citations`, `check_status --check`, `check_baselines --check`, `check_support_matrix`, `check_figures --strict`, `build_book.sh`, `check_book_links`, `check_book_coverage`, `bench_matrix.py --selftest` | — |

A2000 candidate binary `75f887cb…` (nuc11 build of `3df9f12`), base `db041dee…` (`da779c4`). The A2000
smoke's +3.83 % is consistent with the shape table (Qwen3 Q5_K_M's 112 q5_K launches/token now v1);
it is a cross-GPU smoke, not a GB10 bar. On both boxes `cuda_q5k_decode_real_model_tolerance` used the
cached `qwen3-0.6b-q5_k_m.gguf` and passed (GB10 max|Δlogit| 0.4095, A2000 0.3539; greedy 8/8 on both).


### 4.4 Tolerance calibration — 128-step logit / argmax / greedy

Method: `tests/fixtures/bench/identity-134.txt`, greedy, `--repeat-penalty 1.0 --seed 42 -n 128`,
f16 KV, `MINFER_GRAPH_DUMP`; baseline (`da779c4`, q5_K v2) vs candidate (`3df9f12`, q5_K shape
table). No model load in either run skipped an optional weight plane.

| box | model | steps | prefill max\|Δ\| | max\|Δlogit\| (before first div.) | argmax agree | first div. (pos, margins, local Δ) | greedy text |
|---|---|---:|---:|---:|---:|---|---|
| GB10 | Qwen2.5-7B Q5_K_M | 128 decode | — (not dumped by qwen2) | **0.5501** at pos 45 | **128/128** | none | **identical** (690 chars) |
| GB10 | Qwen3-0.6B Q5_K_M | prefill + 128 decode | **0** | **0.5570** | 47/128 | pos 160: margins 0.0696 / 0.0139, Δ 0.3245 | differs from char 188 (634 → 645 chars) |

**Classification (tolerance class, not a regression).** Every first flip is a near-tie whose
reference/candidate top-2 margins (0.0696 / 0.0139) are far below the local max|Δlogit| (0.3245);
the kernel-level class is 1.3–2.1e-7 relative and the end-to-end pre-divergence drift (0.55) is the
same accumulation-order class record 68 measured for 7B/14B rewrites (~0.38–0.39). 7B Q5_K_M — the
primary row — is greedy-identical over 128 tokens; Qwen3-0.6B Q5_K_M (a secondary target, 81/128
argmax agreement after the first flip changes the context) is explicitly tolerance class and the
README carries no bitwise claim for it. `MINFER_MMVQ_V1=1` remains the opt-out back to v1
semantics (already the selected kernel at these ids).

## 5. Formal GB10 A/B and nsys

## 5. Formal GB10 A/B and nsys

Fixture: `scripts/bench_cells/1110-gb10.toml` (`1795926`, amended `72714f6` for the 14B control; the nsys family regexes were corrected after the window in `c526f68`/`d9303cb` — see below), 3 reps × 5 strict alternating rounds, f16 KV, `n_ctx = 4096`, default env; caches dropped before the run; every log has zero `optional weight plane … skipped` lines; `--strict-bars --nsys`.

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-7B Q5_K_M `tg128` | 40.2 | **43.8** | 42.8 | **1.0896×** | **1.0242×** | ≥1.05 / ≥1.00 — **PASS** (separated) |
| Qwen3-0.6B Q5_K_M `tg128` | 297.0 | **337.5** | 348.0 | **1.1362×** | 0.9697× | ≥1.05 — **PASS** (separated) |
| Qwen2.5-7B Q5_K_M `pp2048` | 3,716.5 | 3,696.8 | 3,379.9 | 0.9947× | 1.0937× | ≥0.99 — **PASS** |
| Qwen3-0.6B Q6_K `tg128` | 346.7 | 346.8 | — | 1.0004× | — | ≥0.99 — **PASS** |
| Qwen3-0.6B Q8_0 `tg128` | 295.3 | 295.5 | — | 1.0006× | — | ≥0.99 — **PASS** |
| Qwen2.5-0.5B Q4_K_M `tg128` | 411.3 | 411.2 | — | 0.9998× | — | ≥0.99 — **PASS** |
| Qwen2.5-7B Q4_K_M `tg128` | 54.5 | 54.5 | — | 0.9998× | — | ≥0.99 — **PASS** |
| Qwen2.5-14B Q4_K_M `tg128` | 26.1 | 26.1 | — | 1.0004× | — | ≥0.99 — **PASS** |
| Qwen2.5-14B Q5_K_M `tg128` | 20.3 | **21.0** | — | **1.0345×** | — | ≥0.99 — **PASS** (separated) |

`--strict-bars`: **10/10 bars pass** (0 misses); command/provenance/identity failures 0, nsys expectation failures 0 (exit 0). Greedy identity (134-token prompt × 20 tokens): Qwen3 Q4_K_M `d3636ae6…`, Qwen3 Q6_K `04c38178…`, Qwen3 Q8_0 `04c38178…` and 7B Q4_K_M `03791cfc…` all identical baseline vs candidate. The 7B Q5_K_M decode min (43.71) exceeds both its baseline max (40.22) and llama max (42.82); 14B Q5_K_M min 20.92 > base max 20.31. Prefill is not separated (0.53 % below baseline; the prefill path is untouched and its launch count is unchanged).

**nsys census** (`graph_trace = "node"`, `bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`; 34 nt==1 forwards). The custom families are `q5k_v1 = '^q5_k_q8_mmvq\b'` and `q5k_v2 = '^q5_k_q8_mmvq_v2\b'` (TOML literal strings) so the signature-bearing nsys names are split exactly:

| case | total | q5k_v1 | q5k_v2 | q6k_mmvq | f32_bits_to_i32 | expect |
|---|---:|---:|---:|---:|---:|---|
| 7B Q5_K_M baseline | 16,898 | 0 | 4,760 | 986 | 136 | PASS |
| 7B Q5_K_M candidate | 16,898 | **4,284** | **476** | 986 | 136 | PASS |
| Qwen3 Q5_K_M baseline | 14,518 | 0 | 3,808 | 986 | 136 | PASS |
| Qwen3 Q5_K_M candidate | 14,518 | **3,808** | **0** | 986 | 136 | PASS |
| 14B Q5_K_M baseline | 25,534 | 0 | 6,528 | 1,666 | 136 | PASS |
| 14B Q5_K_M candidate | 25,534 | **5,712** | **816** | 1,666 | 136 | PASS |

The totals are unchanged; the candidate moves exactly the pre-registered launches: 7B 126 of 140 per token (the 14 `id = 18944` `ffn_down` launches stay v2), Qwen3 all 112, 14B 168 of 192 (the 24 `id = 13824` launches stay v2). The 14B control's shape table is `(1024,5120)×24` attn_k, `(7168,5120)×24` fused qkv, `(5120,5120)×72` attn_q+attn_output, `(27648,5120)×48` fused gate+up, `(5120,13824)×24` ffn_down; q6_K 49/token (1,666 in the window).

**nsys expectation correction.** The first formal window's six nsys cases reported `q5k_v1`/`q5k_v2` as 0 and exited 1 although every launch total and every other family matched: the pre-registered custom regexes used `$`, which does not match nsys's signature-bearing kernel names, and the first fix `"…\b"` was a TOML basic string where `\b` is a backspace escape. Commit `c526f68` replaced `$` with `\b`, commit `d9303cb` made the two strings TOML literals (`'…\b'`); the raw CSVs from the first run already yielded the registered counts under the parsed config (verified case by case), and the nsys section was re-collected with `--only nsys` against the same binaries. The timing cells, identity cells, bars and candidate commit were not re-run or changed; the final summary reports **nsys_expected_failures = 0** and exit 0.

## 6. README Performance window and SVG

## 6. README Performance window and SVG

The README Performance table's Qwen2.5-7B Q5_K_M row was refreshed from this window's same-cell medians (llama included in the fixture):

| row | before (record 216) | after |
|---|---|---|
| Prefill pp2048 | 3,723 tok/s (1.103×, llama 3,375) | 3,697 tok/s (1.094×, llama 3,380) |
| Decode tg128 | 39.7 tok/s (0.951×, llama 41.8) | **43.8 tok/s (1.024×, llama 42.8)** |
| Weights+planes | 8.23 GiB | 8.23 GiB (unchanged: no new plane) |

The window note now records three GB10 windows (record 216 for the five remaining non-Qwen3 rows, record 218 for the two Qwen3 rows, record 219 for the 7B Q5_K_M row); the tolerance note adds the #1110 accumulation-order class and the record-219 verdicts; the narrative moves 7B Q5_K_M from the "behind" list to "ahead"; the decode mechanism and shape-floor paragraphs mention the q5_K v1/v2 table. `docs/assets/readme-performance.svg` row 4 was regenerated from the new ratios (prefill 1.094 at x=359.9, decode 1.024 at x=800.0, colour class b→a) with the aria label and footer updated; the caption's decode range is now 0.97–1.12× (min 7B Q8_0 0.975×, max 7B Q4_K_M 1.118×). SVG structure and axes are unchanged (prefill 0.95–1.35, decode 0.70–1.15); values are computed from the medians in §5.

## 7. Scope, memory and follow-ups

- **No new persistent state.** No weight, plane, kernel, launch site, op, format, default or
  environment variable; routing is two pure expressions in `mmvq.rs`/`dispatch.rs`. 7B Q5_K_M
  `Weights+planes` stays 8.23 GiB.
- **Follow-ups.** The `nt 2..=8` q5_K multi kernels now follow the same table (kept bitwise with
  `nt == 1`), so batch/spec identity is unchanged; any future q5_K kernel design (a mixed
  lane/load form for `id <= 8192` or `id > 8192`) should re-run this shape table. The
  Qwen3-0.6B Q5_K_M near-tie flip is the expected accumulation-order class; no issue is filed
  because record 68/#1107 already track that class and the 7B primary is greedy-identical.
- **Lessons.** (1) The file name's "Q5_K_M" hides a mixed-layer recipe and the graph's fusion
  changes the launched `(od,id)` list — count from the node trace, not layer-0 tensors. (2) The
  baseline `MINFER_MMVQ_V1=1` probe isolated q5_K only because q6_K's dense split-plane path
  bypasses `mmvq_v2`; attribution must be checked per path, not per flag name. (3) A per-shape
  selector needs a measured exception: the `id = 18944` `ffn_down` shape keeps v2, and the
  14B Q5_K_M control validated the `id <= 8192` rule on `id = 5120`/`13824`.

<- [218 · #1142 per-input positions/cells i32 memo](./218-positions-cells-i32-memo.md) ·
[Index](./index.md) · [#1110](https://github.com/yusiwen/minfer/issues/1110)
