# 237 · #1200 — host nkv regime: only the live hd-128 f16 decode split-attention sibling launches

> **Result**: D3-4 L1 (record 69) launches **both** partial kernels for `hd == 128` f16-KV decode
> split attention (`gqa_attn_split_partial<KV_LAYOUT_F16,...>` and
> `gqa_attn_split_partial_hybrid<...>`) and lets each self-gate on the device from `positions[0]`:
> with `rpw = ceil(ceil(nkv / ATTN_SPLITS) / 4)` the hybrid owns `rpw >= 16` (`nkv >= 1921`) and the
> incumbent owns the rest, so **one launch per layer is always a dud**. The host already knows `nkv`
> at `nt == 1` causal decode — `GraphAllocator::fill_input_i32` announces `max(position) + 1` on
> every positions fill, the same bound the #862 staging plane and the replay path already track —
> so the backend now passes a **regime** (0 dual / 1 incumbent-only below 1921 / 2 hybrid-only at
> or above) and the f16 launcher skips the dead sibling. Outputs are **bitwise identical**: the removed launch writes nothing and
> the live kernel is the same instantiation. The regime is baked into a captured graph, so
> `CapturedGraph::attn_regime` joins the capture identity (the shape of #153's `kv_layout` check):
> a capture made below 1921 is dropped and re-captured once the positions bound crosses 1921, in
> both directions. **Launch census** (nsys node trace, 34 decode forwards): the hybrid family drops
> **952 → 0** on the 28-layer models, **1,224 → 0** on Qwen3-4B and **1,632 → 0** on 14B; the f16
> incumbent family is unchanged; total launches drop by exactly that count (Qwen3-0.6B Q8_0
> **10,710 → 9,758**, Qwen3-0.6B Q4_K_M 11,662 → **10,710**, Qwen3-4B Q4_K_M 14,926 → **13,702**,
> Qwen2.5-7B Q8_0/Q4_0 11,696 → **10,744**, 7B Q4_K_M 12,614 → **11,662**, 14B Q4_K_M 19,822 →
> **18,190**); the hd-64 control (0.5B Q4_K_M) is unchanged at 9,214, and every other family count
> is unchanged. At long context the switch is symmetric: `bench -p 2048 -n 8 -r 1` baseline
> **7,205** launches (hybrid 448, incumbent 448) → candidate **6,757** (incumbent 0, hybrid 448).
> Clean-window GB10 A/B: primary Qwen3-0.6B Q4_K_M `tg128` **408.64 → 413.55 tok/s =
> 1.0120×** and Qwen3-0.6B Q8_0 `tg128` **302.81 → 305.56 tok/s =
> 1.0091×**; the long-context cell Qwen3-0.6B Q8_0 depth-2048 **224.94 →
> 226.56 tok/s = 1.0072×** (there the removed launch is the incumbent); controls
> 0.9956–1.0048× and `pp512` 0.9956× — all 10 pre-registered bars PASS;
> identities identical, including the crossing identity (1,912-token prompt × 40 tokens whose
> decode crosses `nkv` 1921 at token 9 with a graph captured under regime 1). New tests
> `cuda_attn_regime_mapping_mirrors_the_hybrid_gate`,
> `cuda_attn_split_regime_matches_dual_and_picks_the_live_sibling`,
> `cuda_attn_regime_recaptures_across_h4w_threshold` and
> `cuda_attn_regime_reaches_the_attn_node_through_the_allocator`; mutations M2–M6 red. **Commit**: PR [#1203](https://github.com/yusiwen/minfer/pull/1203) merged as `9a37c6b2` (rebase): code + tests `b39c0fd8`, fixture `4d4b5142`, docs `9a37c6b2`.
> **ADR**: none — the launch selection is host-side and preserves every kernel's arithmetic; no
> format, op, default or capability change. **Date**: 2026-12-30. **Box**: `dgxspark` (aarch64,
> GB10 sm_121, CUDA 13.0) for the censuses, A/B, nsys and suites; `nuc11btmi7` (x86_64, RTX A2000
> 12 GB sm_86, CUDA 12.8.93) for the A2000 suite. **llama.cpp**: `ca3d5a3e1`.
> **Issue**: [#1200](https://github.com/yusiwen/minfer/issues/1200); packed q8_0-KV sibling
> [#1201](https://github.com/yusiwen/minfer/issues/1201).

## 1. Background — one idle launch per layer in the dual dispatch

Record 69 (D3-4 L1) fixed the rows-per-warp pathology of the 4-warp fattn-vec-style split kernel
by launching **both** geometries for `hd == 128` f16-KV decode attention and letting each re-read
`positions[0]` on every replay. The hybrid is live for `rpw >= H4W_MIN_RPW = 16` (`nkv >= 1921`
with `ATTN_SPLITS = 32`) and the 32-thread incumbent for the rest. The dual form keeps a captured
graph valid at every context length without knowing `nkv` at capture time, and record 69 accepted
the dud launch as the price (it measured ~1–2 µs/layer against a 13.9 % hybrid win at 14B @3254).

That price is now the only thing left in the family. The host already knows the window bound at
the one place positions become graph data. `GraphAllocator::fill_input_i32` computes
`rows = max(position) + 1` and announces it through `CudaBackend::note_plane_rows`; at
`nt == 1` causal decode that bound **is** `nkv`. `note_plane_rows` records both a per-buffer map
(the #862 staging-plane hint, keyed by the positions input's node id) and the scalar
`positions_rows` tracked for the replay path. The regime reads the **scalar**. A `positions` input
is `I32`, so `supports_op` assigns it to the CPU backend and the CUDA Attn node reads a
cross-backend staging copy whose buffer id is not the input's node id (observed on Qwen3-0.6B
decode: node 1, staged buffer 64). The per-buffer hint therefore cannot serve the regime, and the
same mismatch means #862's narrowing does not fire in rebuilt graphs
([#1202](https://github.com/yusiwen/minfer/issues/1202)). The scalar is refreshed before every
forward and is the same value `graph_replay_step` compares at replay, so capture and replay agree
by construction. The cost of the idle launch in the 34-forward censuses (baseline, 2 × (16 + 1)
decode forwards):

| model | layers | idle launches | idle µs/token | µs/launch |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 28 | 952 (28/tok) | 27.51 | 0.98 |
| Qwen3-0.6B Q4_K_M | 28 | 952 | 25.66 | 0.92 |
| Qwen3-4B Q4_K_M | 36 | 1,224 (36/tok) | 45.96 | 1.28 |
| Qwen2.5-7B Q8_0 | 28 | 952 | 33.00 | 1.18 |
| Qwen2.5-7B Q4_0 | 28 | 952 | 33.76 | 1.21 |
| Qwen2.5-7B Q4_K_M | 28 | 952 | 33.76 | 1.21 |
| Qwen2.5-14B Q4_K_M | 48 | 1,632 (48/tok) | 68.17 | 1.46 |
| Qwen2.5-0.5B Q4_K_M (hd 64) | 24 | 0 | 0 | — |

At long context the accounting flips. With `bench -p 2048 -n 8 -r 1`, `nkv >= 1921` from the first
decode step, so the hybrid computes and the **incumbent** is the idle launch (baseline: 448 hybrid
+ 448 incumbent; candidate: 448 hybrid + **0** incumbent). The host regime therefore removes one
launch per layer at **every** decode context.

Two facts keep the change small. The hint is already recorded per positions buffer and is
refreshed before every forward (so replay-time validity can be decided on the host), and a
captured graph's identity already carries a kernel-selection tag (`kv_layout`, #153) that a regime
constraint can join exactly.

## 2. Design and implementation

- **`src/cuda.rs`** — `ATTN_REGIME_DUAL` (0), `ATTN_REGIME_INCUMBENT` (1), `ATTN_REGIME_HYBRID` (2)
  and the Rust mirror of the CUDA gate: `ATTN_SPLITS = 32`, `H4W_MIN_RPW = 16`,
  `H4W_MIN_NKV = ATTN_SPLITS * (H4W_MIN_RPW - 1) * 4 + 1 = 1921` (the hybrid is live iff
  `ceil(ceil(nkv / ATTN_SPLITS) / 4) >= H4W_MIN_RPW`).
- **`src/graph/cuda_backend.rs`** — `attn_regime_for_rows` maps the announced bound to a regime
  (`0` unknown / `1` below 1921 / `2` at or above); `decode_attn_regime` applies it only to the
  causal f16 `hd == 128` `nt == 1` path (an explicit window is span/kv-map driven; f32 and packed
  q8_0 launchers ignore the regime) and reads the scalar `positions_rows` that `note_plane_rows`
  sets (see §1 for why not the per-buffer hint). The regime is passed to `gqa_attn_split` /
  `gqa_attn_split_quant` and, while a capture window is open, accumulated as a constraint bit
  (`attn_regime_constraint`). A new `CapturedGraph::attn_regime` field stores it;
  `graph_replay_step` refuses the exec when `attn_regime_captured_ok` says the current positions
  bound implies a different regime — the same destroy-and-restart-warmup path as a moved `pool_gen`
  or `kv_layout`. The warmup counter then re-opens capture three steps later with the other
  sibling. The constraint is reset when a capture opens.
- **`src/cuda/kernels/attention_decode.cu`** — `launch_gqa_attn_split_f16kv` takes `int regime`.
  Under `hd == 128` it launches the incumbent only when `regime != 2` (its `rpw_gate` becomes `0`
  for regime 1, which the host already proved is below the gate) and the hybrid only when
  `regime != 1`; any value other than 1/2 falls back to the dual launch. `hd != 128` and the
  `hd != 128` window branches are unchanged; the combine launch is unchanged. **No launch site is
  added or removed** (203); `tests/fixtures/cuda_launch_sites.tsv` is regenerated for the shifted
  lines.
- **`src/cuda/methods/attention.rs`** — `gqa_attn_split` / `gqa_attn_split_quant` /
  `gqa_attn_split_inner` / `gqa_attn_split_once` carry `regime`; the f16 launcher receives it. The
  local `ATTN_SPLITS` const moves to `crate::cuda::ATTN_SPLITS`. Direct callers of the raw state
  method pass `0` (issue162 launch-site driver, the #1185 probe, `attn_window` fixtures), and the
  packed q8_0 launcher keeps its dual launch (follow-up
  [#1201](https://github.com/yusiwen/minfer/issues/1201)).
- **Tests** — four new gates in `src/graph/cuda_backend/tests/attention.rs`:
  - `cuda_attn_regime_mapping_mirrors_the_hybrid_gate` (pure): the arithmetic mirror
    (`rpw >= 16` ⇔ `nkv >= 1921` for 1..=5000), the hint→regime map, the constraint bits, and the
    capture-identity compatibility table.
  - `cuda_attn_split_regime_matches_dual_and_picks_the_live_sibling` (device, f16 hd 128, nkv
    2/1920/1921/2048/4095): direct launches at regimes 0/1/2, the hint-selected regime bitwise
    equal to the dual launch, incumbent-only vs dual **differing bitwise** above the boundary (the
    non-vacuity canary for the re-capture gate), all three regimes within the established 1e-4 f16
    split tolerance of the CPU reference, the node dispatch honouring the hint, and `decode_attn_
    regime` returning dual for a windowed node and for `hd != 128`.
  - `cuda_attn_regime_recaptures_across_h4w_threshold` (device): a scheduler-protocol decode graph
    (q/positions inputs, `kvcache_load`, one hd-128 f16 Attn node) walks `nkv` 1901 → 1930 and back
    1901 → 1907. Capture opens at step 3 (pos 1902) under regime 1; steps 1903–1919 replay; pos
    1920 (`nkv 1921`) drops the exec, runs direct, and pos 1922 re-captures under regime 2; pos
    1900 then forces the same transition back to regime 1. Every step is bitwise identical to the
    graphs-disabled dual-launch reference, and the observed `(captured count, regime mask,
    replayed)` trace is asserted step by step.
  - `cuda_attn_regime_reaches_the_attn_node_through_the_allocator` (device): the **real**
    `GraphAllocator` + `BackendScheduler` path with an I32 `positions` input (CPU-assigned, staged
    to the CUDA Attn node) — the shape that exposed the hint-key mismatch during implementation.
    It walks 1899–1902, crosses at 1920–1923 and asserts the captured-mask trace `[0] → [0, 1] →
    [0] → [0, 2]` (the Attn split carries the constraint; the load split stays 0), every step
    bitwise equal to the graphs-disabled reference.

## 3. Launch census — the bar

Node-trace censuses, `bench -p 0 -n 16 -r 1 --n-ctx 4096`, `MINFER_BENCH_WARMUP_MS=0`,
`MINFER_CACHE_TYPE=f16`, 34 decode forwards; baseline = master `5bc36811` binary `9c11e394…`,
candidate = this branch's binary `ada111f2…`; the fixture censuses live in
`~/.cache/minfer/1200/bench-gb10-final/nsys/` and the pre-window baselines in
`~/.cache/minfer/1200/nsys/` (the fixture pins all 16 cases, baseline and candidate):

| model | hybrid launches | incumbent launches | total launches | saved /token |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 952 → **0** | 952 → 952 | 10,710 → **9,758** | **28** |
| Qwen3-0.6B Q4_K_M | 952 → **0** | 952 → 952 | 11,662 → **10,710** | **28** |
| Qwen3-4B Q4_K_M | 1,224 → **0** | 1,224 → 1,224 | 14,926 → **13,702** | **36** |
| Qwen2.5-7B Q8_0 | 952 → **0** | 952 → 952 | 11,696 → **10,744** | **28** |
| Qwen2.5-7B Q4_0 | 952 → **0** | 952 → 952 | 11,696 → **10,744** | **28** |
| Qwen2.5-7B Q4_K_M | 952 → **0** | 952 → 952 | 12,614 → **11,662** | **28** |
| Qwen2.5-14B Q4_K_M | 1,632 → **0** | 1,632 → 1,632 | 19,822 → **18,190** | **48** |
| Qwen2.5-0.5B Q4_K_M (hd 64 control) | 0 → 0 | 816 → 816 | 9,214 → **9,214** | 0 |

Every other kernel family count is unchanged in every case (the fixture pins `add_rms`, `rms`,
`swiglu_f32`, `swiglu_f32_quant_pad40`, `swiglu_quant_pad40`, `attn_bias_rope_store_f32`,
`gqa_attn_split_combine`, the model's MMVQ families, and the incumbent-f16 count). The 0.5B
control has no hybrid launch to remove: `hd == 64` never had the dual dispatch.

**Long-context census** (direct `nsys profile -t cuda --cuda-graph-trace=node` on
`bench -p 2048 -n 8 -r 1 --n-ctx 4096`, `MINFER_CACHE_TYPE=f16`, `MINFER_BENCH_WARMUP_MS=0`;
files `~/.cache/minfer/1200/nsys/{base,cand}-06bq80-long2048.kernels.csv`): 2 prefill + 16 decode
forwards × 28 layers → baseline total **7,205** launches, hybrid **448**, f16 incumbent **448**,
combine 448; candidate total **6,757**, hybrid 448, f16 incumbent **0**, combine 448. The switch
is symmetric: at `nkv >= 1921` the hybrid is the live kernel and the removed launch is the
incumbent (whose kernel time was 372.9 µs for the 448 idle launches).

## 4. Formal GB10 A/B, identity and nsys

Clean window (`~/.cache/minfer/1200/bench-gb10-final/`; page cache dropped, GPU idle; baseline =
master `5bc36811` binary `9c11e394…`; candidate = this branch's binary `ada111f2…`; 5 alternating
rounds × 3 reps, f16 KV, `n_ctx 4096`, zero optional-plane skips on every cell):

| cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M tg128 (primary) | 408.64 | 413.55 | **1.0120×** | 365.96 | 1.1301× |
| Qwen3-0.6B Q8_0 tg128 (primary) | 302.81 | 305.56 | **1.0091×** | 290.81 | 1.0507× |
| Qwen3-0.6B Q8_0 depth-2048 (long context) | 224.94 | 226.56 | **1.0072×** | 225.30 | 1.0056× |
| Qwen3-4B Q4_K_M tg128 | 90.77 | 91.21 | 1.0048× | 78.57 | 1.1609× |
| Qwen2.5-7B Q4_K_M tg128 | 55.33 | 55.39 | 1.0011× | 47.54 | 1.1652× |
| Qwen2.5-7B Q4_0 tg128 | 58.22 | 58.30 | 1.0014× | 54.91 | 1.0617× |
| Qwen2.5-7B Q8_0 tg128 | 30.88 | 31.01 | 1.0042× | 30.80 | 1.0067× |
| Qwen2.5-14B Q4_K_M tg128 | 26.31 | 26.20 | 0.9958× | 24.06 | 1.0889× |
| Qwen2.5-0.5B Q4_K_M tg128 (hd 64 control) | 430.92 | 430.73 | 0.9996× | 391.81 | 1.0993× |
| Qwen3-0.6B Q8_0 pp512 (prefill control) | 29,326.60 | 29,198.77 | 0.9956× | 24,247.79 | 1.2042× |

The pre-registered gain bars were Qwen3-0.6B Q4_K_M ≥ 1.006 (expected ~1.010), Qwen3-0.6B Q8_0
≥ 1.004 (expected ~1.008) and the depth-2048 cell ≥ 1.002 (expected ~0.005 in the candidate's
favour). The non-regression floors were ≥ 0.995 on the other seven cells.

Bar verdicts: the three gain bars pass — Qwen3-0.6B Q4_K_M **1.0120×** (≥ 1.006 **PASS**),
Qwen3-0.6B Q8_0 **1.0091×** (≥ 1.004 **PASS**), depth-2048 **1.0072×** (≥ 1.002 **PASS**). The
seven non-regression floors (≥ 0.995) pass too: C4B 1.0048× **PASS**, C7Q4 1.0011× **PASS**,
C7Q40 1.0014× **PASS**, C7Q80 1.0042× **PASS**, C14 0.9958× **PASS**, C05 0.9996× **PASS**,
PRE 0.9956× **PASS**.

**Greedy identity** (`.../identity/`): both identities are identical across baseline, candidate
and the candidate's `MINFER_NO_CUDA_GRAPH=1` direct arm. The crossing identity
(`gb10-06b-q80-1912x40-identity-1200`, Qwen3-0.6B Q8_0, prompt
`tests/fixtures/bench/identity-1900.txt`, 1,912 prompt tokens, 40 generated) prefills 1,912 tokens
and decodes 1,912..1951: the decode graph is captured on the third step (pos 1914, regime 1),
replays through nkv 1920, and at pos 1920 (nkv 1921) the re-capture path runs mid-generation. Its
continuation sha256 is `6c1e7fd1…` (all three arms); the 155-token 7B Q8_0 identity is
`a1cacc4a…`.

**nsys decode censuses** (fixture cases `gb10-1200-*`): `expect=PASS` on all sixteen cases (see
§3); `--strict-bars` clean.

## 5. Verification — tests, mutations, suites, A2000

- **New tests**: the four gates above pass **1 / 0** each on GB10 and on the A2000.
- **Mutations** (`~/.cache/minfer/1200/logs/mutations.log`): M2 drops the replay regime check →
  the crossing gate fails at pos 1920 (bitwise divergence from the dual reference); M3 makes
  `decode_attn_regime` always return dual → the node-dispatch assertion fails (`nkv=3: hint 3
  mapped to the wrong regime`) and the crossing gate fails (capture mask 0, not 1); M4 moves
  `H4W_MIN_NKV` 1921 → 1922 → the pure mirror test and the parity gate fail (`nkv=1921: the
  hint-selected regime must be bitwise identical to the dual launch`); M5 inverts the hint→regime
  map → both fail; M6 drops the capture-constraint reset → the crossing gate reads mask `[3]` on
  the re-capture (expected `[2]`); the allocator-driven gate fails under M2/M3/M4/M5 too. Restored
  source turns all four gates green; source clean after every mutation.
- **Suites**: GB10 CUDA `scripts/cuda_test.sh --no-fail-fast` engine lib **748 / 0 / 23**,
  all targets **962 / 0 / 64**; A2000 (nuc11, CUDA 12.8.93, A2000 UUID pinned) engine lib
  **750 / 0 / 24**, all targets **964 / 0 / 65**; real-model gates **35 / 0** on
  both the 0.5B and Qwen3-0.6B Q8_0 configs on both boxes; on GB10 `MINFER_TEST_ISSUE162=1` **5 / 0**
  and **203 / 203** sites, and `compute-sanitizer --tool memcheck` on the two device tests
  (1 / 0 each) 2/0 with 0 errors; CPU suites unchanged; non-CUDA `cargo check`
  (default-features tests, `--no-default-features`, `minfer-cli`) green; `rustfmt` 1.97.1 and
  `git diff --check` clean.
- **Docs**: all doc gates green (links, hashes + selftest, line anchors 0 missing, counts,
  includes, copies, citations, pins 16/16, anchor drift 0 stale, status, baselines + selftest, book
  build/links/coverage, figures `--strict`, ADR, env vars, support matrix, dead code oracle
  cpu/cuda PASS with 0 additions, source layout, `git diff --check`); README figure rendered in
  headless Chromium at 1120 CSS px 2× DPR in light and dark
  (`~/.cache/minfer/1200/svg/{light,dark}.png`).

## 6. README refresh, ledger and scope

Nine README decode cells were refreshed from this window (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B
Q8_0/Q4_K_M, Qwen3-4B Q4_K_M, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M), the SVG
regenerated and rendered, and the README decode paragraph and window list updated (twelve GB10
windows). `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml` moved to 748/962 (GB10) and
750/964 (A2000) with the +3 tests and the 203-site count. SUMMARY/index/`CUDA_OPTIMIZATION.md`/
`CUDA-DECODE-CAMPAIGN.md` landed rows; `CUDA-BACKEND-DESIGN.md` gained the attention dispatch +
capture-identity notes; `COMPUTE-GRAPH-DESIGN.md` gained the capture-identity line; walkthrough 15
and the verification pins moved to the merged code commit. The #1157 branch record was renumbered
237 → 238 (branch `fix/1157-c4-pre-divergence`, record
238) before this record took 237.

## 7. Follow-ups and lessons

- **[#1202](https://github.com/yusiwen/minfer/issues/1202)** — #862's per-buffer plane-row hint is
  keyed by the positions input's node id while the prefill staging-plane consumer reads the staged
  buffer id, so the window narrowing does not fire in rebuilt graphs (the tests call
  `note_plane_rows` with the buffer id directly). #1200's regime reads the scalar `positions_rows`
  instead; the #862 consumer and an allocator-driven gate are the follow-up.
- **[#1201](https://github.com/yusiwen/minfer/issues/1201)** — the packed q8_0-KV launcher
  (`launch_gqa_attn_split_q8_0`) has the same dual launch through
  `gqa_attn_split_partial_hybrid_q8_0` (#848). q8_0 KV is opt-in (record 223), so it was left out
  of this change. The regime plumbing is already in place; only the packed launcher and its
  capture-identity gate need extending.
- **#1193** (Qwen2 `cells` precreate, blocked by the #678 MacBook gate), **#1135/#1142**, **#1151**
  (`od = 1024` residual), **#1170** (A2000 7B prefill), **#1153/#856** (Metal), **#1112** (TMA
  prefill) are unchanged.
- **Lesson (a host-known device gate is a launch-selection lever, not a kernel change)**: the
  D3-4 L1 dual dispatch was built because the *device* had to decide between two geometries at
  replay. Once the host holds an exact bound (`nkv` from the #862 positions hint), the same
  decision can be made at launch time. Keep the dual form as regime 0 for every path whose bound
  the host does not know (windows, direct kernel drivers, the packed launcher).
- **Lesson (a capture bakes in launch selection)**: any host decision that changes the set of
  recorded kernels must join the captured-graph identity, or a replay past the decision boundary
  runs the wrong kernel set. The `kv_layout` check (#153) gave the exact shape: one more
  compatibility predicate on the existing destroy-and-restart-warmup branch, plus a test that
  walks the boundary in both directions.
