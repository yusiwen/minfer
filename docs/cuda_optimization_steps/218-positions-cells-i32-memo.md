# 218 · #1142 — per-input positions/cells i32 conversion memo (Q8_0 primary bar MISSED; Q4_K_M passed)

> **Result**: `positions_i32` now keeps its per-input device scratch (the `4c52802` clobber fix) and
> memoizes the f32-bits→int32 conversion per input buffer for one execution window. Qwen3-0.6B decode
> census: **Q4_K_M 17,238 → 14,518 launches** (507 → 427/token, exactly −80) and **Q8_0 16,286 →
> 13,566** (479 → 399/token, −80); prefill **1,300 → 1,085**; all six nsys `expect` sets pass.
> Qwen3-0.6B Q4_K_M `tg128` **378.2 → 387.0 tok/s (+2.33 %, 1.0233× baseline, 1.0201× llama)** — the
> pre-registered ≥1.02 baseline bar **PASSED** (separated) and the row crosses llama.cpp parity.
> Qwen3-0.6B Q8_0 `tg128` **291.6 → 296.8 tok/s (+1.77 %, 1.0177× baseline, 0.9900× llama)** — the
> pre-registered ≥1.02 baseline bar **MISSED** by 0.23 points (separated; a magnitude miss). All five
> controls pass (Q8_0 prefill 1.0012×, Q4_K_M prefill 1.0067×, 0.5B 1.0227×, 7B 1.0041×, 14B
> 1.0027×); greedy identity is identical for both Qwen3 files (`04c38178…`, `d3636ae6…`). Logits and
> all 28 layers' written K/V cell payloads are bit-identical memo-on vs memo-off (Q8_0 4 steps,
> Q4_K_M 8). `f32_bits_to_i32` is **4.00 launches/token**, at the issue's ≤4 ceiling, and the total
> census drops by exactly the issue's ~80 launches/token. `#1142` remains open for the remaining Q8_0
> gap.
> **Bar** (pre-registered 2026-12-28 in `scripts/bench_cells/1142-gb10.toml` at commit `d54db83` and
> on issue #1142; the nsys expectation was corrected at `1023afe` after the candidate dry run, with
> the bars unchanged): Qwen3-0.6B Q4_K_M `tg128` candidate/baseline **≥ 1.02**; Qwen3-0.6B Q8_0
> `tg128` candidate/baseline **≥ 1.02**; controls (Qwen3 Q8_0/Q4_K_M pp2048, Qwen2.5-0.5B/7B/14B
> Q4_K_M tg128) candidate/baseline **≥ 0.99**; greedy identity equal — **6/7 bars pass, 1/7 miss
> (Q8_0 primary)**. The issue's conversion acceptance (`f32_bits_to_i32 ≤ 4/token`) is met at
> **4.00/token**; bitwise logits and all-layer K/V are asserted by the gates below.
> **Commit**: candidate `1349b3c` (fixture `1023afe`; binary `7ba63973…`). **Base**: post-#1135
> master `f2ac6fa` (binary `8e6a3385…`). **Date**: 2026-12-28. **Box**: `dgxspark` (aarch64, GB10
> sm_121, CUDA 13.0, Rust 1.100.1). **llama.cpp**: `ca3d5a3e1` (`ba18aeb9…`). **Issue**:
> [#1142](https://github.com/yusiwen/minfer/issues/1142).

## 1. Background — what the positions conversion cost

Qwen3-0.6B runs 28 layers; each layer's QKV/fused epilogue, RoPE and attention consume I32 input
buffers whose elements are `f32::from_bits` bit patterns (`positions`, `cells`, `attn_span`). The
CUDA backend converts them on the device with the `f32_bits_to_i32` kernel, so the hot path never
syncs with the host. Before this change, `positions_i32` allocated **one scratch per source input**
(fixing the `4c52802` shared-scratch clobber, where the second input overwrote the first before its
launch ran) but launched the conversion on **every consumer request**. On Qwen3-0.6B that was
**84 launches/token** (56 QKV + 28 attention, 0.8 µs each ≈ **67–72 µs/token** of kernel time) for
both Q8_0 and Q4_K_M, plus 112 conversions per prefill forward.

The D3-7 memo (record [72](./72-d3-7-attnv-mmvq-rms.md)) once cut the 14B step from 239.6 to 1.2
conversions. Commit `4c52802` removed it because one shared scratch and one memo entry between
`positions` and `attn_span` clobbered a windowed graph. With per-input scratch already in place, the
memo can return safely keyed by input buffer id. The ticket's measured target was `f32_bits_to_i32`
**≤ 4 launches/token** and a total census `~80` launches/token lower; its proposed throughput bar was
candidate/baseline ≥1.02 on both Qwen3 files.

## 2. Design and implementation

- **Per-input memo.** `CudaBackend` keeps `pos_scratch: HashMap<id, (ptr, bytes)>` unchanged and adds
  `pos_memo: HashMap<id, (exec_gen, pool_gen)>` plus `exec_gen: u64`. A `positions_i32(id)` hit
  requires the same execution generation, the same `pool_gen`, and a scratch that still covers the
  buffer. It then returns that input's scratch pointer without launching a kernel. A miss launches
  `bits_to_i32` once and records the entry. Different inputs always use different scratches, so
  `positions` and `attn_span` cannot alias.
- **Invalidation at every boundary.** `synchronize()` (end of execution) and `retire()` (a CUDA split
  boundary that does not block the host) both advance `exec_gen` and clear `pos_memo`, next to the
  `MmqCache` clear. `write_host_window` drops the entry of the input it overwrites (belt-and-braces
  for a direct-launch step that changes positions without a window boundary). A `pool_gen` bump (a
  positions-scratch growth, prefill staging-plane growth, or any pool allocation) invalidates hits,
  so a pointer embedded in a captured graph can never be reused stale. Opening a capture window
  clears the memo, so the conversion kernel is always recorded; replay re-executes that recorded
  kernel against the input's fresh contents.
- **No new launch site, kernel, op, plane, default or environment variable.** Production behavior
  changes only in `src/graph/cuda_backend.rs`; Metal and CPU paths are untouched. The test-only
  hooks (`set_pos_memo_enabled_for_test`, `pos_conversion_count_for_test`) are `#[cfg(test)]`.
- **Stale docs/comments fixed (#1141).** `CUDA-BACKEND-DESIGN.md` (cache table, `synchronize()` row,
  Caches paragraph, replay contract), walkthrough `15-cuda-backend.md`, `COMPUTE-GRAPH-DESIGN.md`,
  record 72's history note and the cuda tutorial now state the per-input memo, the `4c52802` removal
  reason and every invalidation point.

## 3. Why the census falls by exactly 80 launches/token, not 82

The pre-registration estimated 69 conversions in the 34-forward nsys window (2.03/token), assuming
one positions-using CUDA split per forward. The candidate dry run showed **136** (4.00/token). The
difference is graph structure, not a missed memo hit:

- Qwen3's decode graph has **two CUDA splits that consume `positions_i32`**. The I32 inputs are
  CPU-assigned: `cells` is predeclared after the embedding (`precreate_cells_input` from #1109/#1135),
  and layer 1's lazily created `attn_span`/`seq_ids` inputs add a second CPU split before attention.
  The scheduler retires the CUDA split at each boundary, which advances `exec_gen` and clears the
  memo. Each split therefore converts `positions` and `cells` once: **2 + 2 = 4 conversions per
  forward**. The 34-forward census is exactly 34 × 4 = 136; the total drops by 2856 − 136 = 2720
  launches = **80/token**, the issue's stated target.
- **Prefill** (two forwards, never captured) has three positions-using CUDA splits from the lazy
  `cells`, `attn_span` and `seq_ids` inputs. The first forward takes 5 conversions (two scratch
  allocations, the layer-1 attention conversion after the second allocation, and layer 2's
  re-conversions after the first staging-plane `pool_gen` bump); the second takes 4. That is **9**
  conversions over two forwards (224 → 9; total launches 1,300 → 1,085).
- The original fixture expectation (69/7) was corrected to the observed split model in `1023afe`
  after the candidate nsys dry run and documented on issue #1142. The bars were not changed. The
  acceptance ceiling is `≤ 4/token`; the implementation lands exactly on **4.00/token**. A future
  lever that predeclares the lazy CPU inputs at graph head would merge the splits and halve the
  remaining conversions (2/token), but that is a separate graph-structure change.

## 4. Verification

### 4.1 New gates

`graph::cuda_backend::tests::positions_memo` (6 tests, all `#[cfg(feature = "cuda")]`) and
`positions_memo_real` (1 test), **7 passed / 0 failed / 0 ignored** on GB10:

- `cuda_windowed_kv_store_positions_and_attention_span_stay_independent` — the exact `4c52802`
  shape: KV store and two RoPE nodes consume `positions`, attention reads a different `attn_span`,
  and a post-attention RoPE consumes `positions` again. It asserts stored K rows against a scalar
  RoPE oracle, V rows bitwise, unwritten rows zero, single-row query output bitwise equal to its V
  row, and full attention against an independent host oracle. It also checks memo-on/off bitwise
  equality and 3 vs 5 conversions.
- `cuda_direct_launch_reconverts_positions_and_cells_between_steps` — graphs disabled, two steps
  with changed `positions`/`cells` and spans. The second step's K row is roped at the new position,
  accumulated KV and host attention match, and memo-off is bitwise equal; 3/step vs 4/step
  conversions.
- `positions_memo_is_invalidated_at_every_boundary` — direct checks that a partial
  `write_host_window`, `synchronize()`, `retire()`, a `pool_gen` bump from `alloc_buffer`, another
  input's scratch growth, and a full `write_host` each remove/invalidate the entry and re-convert
  (with fresh scalar-RoPE output).
- `cuda_captured_decode_graph_records_and_replays_positions_conversions` — decode-shaped causal graph
  through the scheduler, warmup → capture → replay over changed positions/cells: bitwise
  outputs/KV each step vs direct launches, host oracle, single-row step-0 output, one cached graph,
  and the expected conversion deltas (direct 3,2,2,2,2,2; capture 3,2,2,0,0,0).
- `positions_memo_clears_when_a_capture_window_opens_and_replay_re_reads_inputs` — direct capture
  window: memo dropped at window open, fresh conversion recorded inside, replay after overwriting
  the input reads new values with zero extra `positions_i32` calls.
- `cuda_positions_memo_on_and_off_are_bitwise_identical_on_a_decode_graph` — full 4-step decode
  differential: bitwise outputs/KV every step, host oracle, 9 vs 16 conversions.
- `positions_memo_real` — Qwen3-0.6B Q8_0 and Q4_K_M, f16 KV, prefill + 4/8 greedy decode steps:
  memo-on vs memo-off logits and all 28 layers' K/V cell payloads bit-identical; conversions
  16 vs 256 on both files.

The six synthetic gates also pass with `MINFER_TEST_CAPTURE_WARMUP=1`, `MINFER_SYNC_COPIES=1` and
`MINFER_NO_CUDA_GRAPH=1` (6 passed each), pinning that the memo is independent of the capture-warmup
seam, the async-copy path and graph replay.

### 4.2 Mutation evidence (each mutation reverted after the run)

| mutation | failing gate(s) | result |
|---|---|---|
| share one scratch for all inputs (the `4c52802` regression) | `cuda_windowed_kv_store_positions_and_attention_span_stay_independent` | **0 passed / 1 failed** (`assert_close` on the clobbered K/V rows) |
| drop `pool_gen` from the hit predicate | boundary, windowed, capture, differential | **2 passed / 4 failed** (`pool_gen` arm; count checks in the other gates) |
| remove `write_host_window`'s memo clear | boundary | **5 passed / 1 failed** (`write_host_window` arm) |
| remove `synchronize()`'s `exec_gen`/clear | boundary | **5 passed / 1 failed** (`synchronize` arm) |
| remove `retire()`'s `exec_gen`/clear | boundary | **5 passed / 1 failed** (`retire` arm) |
| remove the capture-open clear | capture-window gate | **5 passed / 1 failed** (`positions_memo_clears_when_a_capture_window_opens…`) |

The scheduler capture gate alone stays green without the capture-open clear because the preceding
`synchronize()` already clears the entry; the dedicated capture-window gate is what pins that line.

### 4.3 Full gates

- **Full CUDA suite** (`scripts/cuda_test.sh --no-fail-fast`, GB10): **934 passed / 0 failed / 64 ignored**
  across the 15 targets — engine lib **720 / 0 / 23** (713 + the 7 new tests), CLI bin 168 / 0 / 35,
  integration 46 / 0 / 6. The same suite measured on nuc11 / RTX A2000: **936 / 0 / 65** — engine lib
  **722 / 0 / 24**, CLI bin 168 / 0 / 35, integration 46 / 0 / 6.
- **Real-model gates** (`FEATURES=cuda scripts/real_model_gates.sh`, `--ignored`): 0.5B **35 / 0 / 0**
  (114.77 s) and Qwen3-0.6B Q8_0 **35 / 0 / 0** (116.47 s).
- **compute-sanitizer** (`--tool memcheck --target-processes all --error-exitcode 1`): `positions_memo`
  **6 / 0** and `positions_memo_real` **1 / 0**, **0 errors** each (real-model arm 11.27 s).
- **issue162** (`MINFER_TEST_ISSUE162=1 scripts/cuda_test.sh issue162`): **5 / 0**; launch-site audit
  **190 / 190** sites and 178 / 178 unique tokens with 0 missing/extra;
  `check_cuda_launch_returns.py --check-fixture tests/fixtures/cuda_launch_sites.tsv` passes (no new
  site).
- **nuc11 / RTX A2000 12 GB (CUDA 12.8, Rust 1.97.1)**: targeted `positions_memo` 6/0,
  `positions_memo_real` 1/0, `cuda_fused` 2/0, issue162 5/0 (190/190), memcheck 6/0 + 1/0 (0 errors);
  full suite **936 / 0 / 65**. Smoke `bench -p 0 -n 128 -r 3` (f16 KV, n_ctx 4096, 3 alternating
  rounds, 9 measured reps per arm): Q8_0 **218.54 → 221.54 tok/s (+1.37 %)**, Q4_K_M **252.39 →
  256.33 (+1.56 %)**, candidate ahead in all 6 paired rounds, zero optional-plane skips. This is a
  smoke, not a formal bar verdict; A2000 is not as fixed-launch-bound and does not reach GB10's 1.02
  bar.
- **Doc gates and #1141**: every doc gate passes on the final tree — `check_docs_links` (2,481 links in
  399 files), `check_doc_line_anchors` (0 misses), `check_doc_pins` (16 chapters, 0 findings),
  `check_anchor_drift origin/master` (0 stale), `check_doc_hashes` (1,306 tokens, 0 unexcused),
  `check_doc_includes`, `check_doc_counts`, `check_doc_code_copies`, `check_doc_citations`,
  `check_book_links` (380 pages), `check_book_coverage`, `check_figures --strict` (52 figures, 0
  errors), `check_baselines --check`, `check_status --check`, `bench_matrix --selftest`. The 62 source
  anchors, 3 `{{#include}}` ranges and walkthrough 08/15 pins were repointed for the source shift; the
  #1141 stale-memo descriptions are fixed in the docs listed in §2.

## 5. Formal GB10 A/B and nsys

Fixture: `scripts/bench_cells/1142-gb10.toml` (`1023afe`), 3 reps × 5 strict alternating rounds,
f16 KV, `n_ctx=4096`, default env, page cache evicted before the window (free 116 GiB of 121 GiB);
all 90 cell logs have zero `optional weight plane ... skipped` lines. Baseline = post-#1135 master
`f2ac6fa` (`8e6a3385…`); candidate = `1349b3c` (`7ba63973…`); llama.cpp `ca3d5a3e1` (`ba18aeb9…`;
seen in every run JSON). Output `/tmp/bench-1142`.

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B Q4_K_M `tg128` | 378.2 | **387.0** | 379.4 | **1.0233×** | **1.0201×** | ≥1.02 baseline — **PASS** (separated) |
| Qwen3-0.6B Q8_0 `tg128` | 291.6 | **296.8** | 299.8 | **1.0177×** | 0.9900× | ≥1.02 baseline — **MISS** (separated) |
| Qwen3-0.6B Q8_0 `pp2048` | 28,377 | 28,411 | 23,019 | 1.0012× | 1.2342× | ≥0.99 — PASS |
| Qwen3-0.6B Q4_K_M `pp2048` | 29,521 | 29,720 | 22,449 | 1.0067× | 1.3239× | ≥0.99 — PASS |
| Qwen2.5-0.5B Q4_K_M `tg128` | 394.6 | 403.5 | — | 1.0227× | — | ≥0.99 — PASS |
| Qwen2.5-7B Q4_K_M `tg128` | 54.3 | 54.5 | — | 1.0041× | — | ≥0.99 — PASS (separated) |
| Qwen2.5-14B Q4_K_M `tg128` | 26.0 | 26.1 | — | 1.0027× | — | ≥0.99 — PASS |

`--strict-bars`: **6/7 bars pass, 1 miss** (Q8_0 primary); command/provenance/identity failures 0;
greedy 134-token prompt × 20 tokens identical on both files (`04c38178…` Q8_0, `d3636ae6…` Q4_K_M).
The 0.5B control also benefits (a Qwen2.5 decode graph converts positions/cells too); 7B/14B move
by +0.4 %/+0.3 %. The Q4_K_M prefill baseline had one 27,151 tok/s outlier round (the other four
were 29,276–29,686); its median 29,521 is unaffected and the cell is not separated.

**nsys census** (`graph_trace="node"`, `bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`; 34
decode forwards / 2 prefill forwards): all six expect sets pass, including every family count.

| case | `f32_bits_to_i32` | total launches |
|---|---:|---:|
| Q4_K_M decode baseline → candidate | 2,856 → **136** (4.00/token) | 17,238 → **14,518** (507 → 427/token) |
| Q8_0 decode baseline → candidate | 2,856 → **136** (4.00/token) | 16,286 → **13,566** (479 → 399/token) |
| Q4_K_M prefill baseline → candidate | 224 → **9** | 1,300 → **1,085** |

All other family counts are unchanged from #1135. In the nsys kernel-time sums, `f32_bits_to_i32`
falls **68.3 → 3.8 µs/token** (Q8_0) and **72.4 → 3.8 µs/token** (Q4_K_M): a ~64–69 µs/token
saving. The wall deltas are **−59 µs/token** for Q8_0 (3.429 → 3.370 ms) and **−60 µs/token** for
Q4_K_M (2.644 → 2.584 ms), matching the conversion kernel time; the remainder is window noise. The
Q8_0 primary bar needed ~67 µs/token at this window's baseline; the measured wall saving was
59 µs/token, leaving the bar 0.23 percentage points beyond the measured gain. The Q8_0 row is still
0.990× llama; Q4_K_M is 1.020×.

## 6. README Performance window and SVG

README's two Qwen3-0.6B rows are refreshed from this window (candidate `1349b3c` / binary
`7ba63973…`; same-window llama); the other six rows remain record 216. Qwen3-0.6B Q8_0: prefill
28,411 tok/s / 1.234×, decode 296.8 tok/s / 0.990× (llama 299.8); Qwen3-0.6B Q4_K_M: prefill 29,720
/ 1.324×, decode 387.0 / 1.020× (llama 379.4). The SVG is regenerated from these medians (record-218
footer; axes unchanged at prefill 0.95–1.35 and decode 0.70–1.15; the Q4_K_M decode marker moves to
the green parity-ahead side) and the README tolerance-class note lists #1142 as bitwise and records
the 6/7 bar verdict. `Weights+planes` is unchanged (1.86 GiB Q8_0, 1.00 GiB Q4_K_M — no new plane).

## 7. Scope, memory and follow-ups

- **No new kernel, launch site, op, plane, format or default.** One new in-memory map per backend
  (`pos_memo`) and a `u64` execution generation; the per-input scratch allocation already existed.
  No change to Metal/CPU paths or to the Qwen3 graph builder.
- **Correctness class:** `__float_as_int` on the same input bytes is exact. The real-model gate
  compares memo-on vs memo-off logits and all 28 layers' K/V cell payloads bitwise on Q8_0 and
  Q4_K_M; the pinned 134×20 greedy identity is identical.
- **What remains:** [#1142](https://github.com/yusiwen/minfer/issues/1142) stays open for the Q8_0
  primary bar (1.0177× vs ≥1.02; 0.990× llama, ~−8 µs/token short of the bar at this window).
  Remaining Qwen3-0.6B fixed work: 28 attention-output `quantize_q8_0_pad40` launches/token and the
  attention/epilogue kernels; a split-collapse follow-up could predeclare the lazy CPU inputs to
  move the 4 conversion launches/token to 2 and remove a CUDA split boundary (not included here to
  keep one lever/one record). [#1141](https://github.com/yusiwen/minfer/issues/1141) is fixed by the
  doc updates in this change and closes with it.
- **Lessons:** (1) the pre-registered launch model must include the graph's CPU-input splits: a
  memo window ends at `retire()`; (2) a per-input key is the correctness fix, and the
  execution-generation/`pool_gen` pair is what makes the cache safe; (3) a conversion kernel is
  ~0.8 µs, so 80 launches/token buys ~60 µs/token (~2 %), and a 2 % bar on Q8_0 is edge-of-noise
  in magnitude; (4) when a dry run contradicts a pre-registered expectation, correct the fixture
  and say so on the issue, keeping the bars unchanged.
