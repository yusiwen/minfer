# 245 · #1228 — Fuse the hd-128 f16 decode attention partial+combine into one launch

> **Result**: Qwen3-0.6B Q8_0 `tg128` **311.99 → 315.68 tok/s = 1.0118× baseline / 1.0485× llama**
> (301.08, `ca3d5a3e1`); same-binary candidate vs `MINFER_NO_ATTN_FUSE=1` **313.23 → 315.68 =
> 1.0078×**. The f16 hd-128 causal incumbent decode arm now runs its 32 split partials in shared
> memory and the unchanged combine body (including the #1185 pad40 epilogue) in one 1024-thread
> block per head — one launch per layer instead of two. nsys census over 34 forwards: partial
> **952 → 0**, combine **952 → 0**, fused **0 → 952**, total **9,758 → 8,806** launches (28
> fewer per token on the 28-layer 0.6B). `o` and the pad40 q8 bytes are bitwise equal to the pair;
> identity is identical on the 134- and 1,912-token prompts (the latter crosses nkv = 1921 at token
> 9); zero optional planes are skipped. The A2000 window reproduces the gain (**227.06 → 230.66
> tok/s = 1.0159× baseline, 1.0155× same-binary**; controls 0.9994–0.9999×).
> **Bar**: issue [#1228](https://github.com/yusiwen/minfer/issues/1228) (filed 2027-01-01, bars
> recorded before any formal candidate run): GB10 primary candidate/baseline **≥1.006** (0.995
> floor), same-binary candidate/unfused **≥1.004**, controls ≥0.995, candidate/llama **≥1.00**;
> A2000 primary **≥1.006**, same-binary **≥1.004**, controls ≥0.995; identity identical on both
> boxes; zero skipped planes on GB10. Verdict: **14/14 bars MET** — GB10 primary 1.0118× / 1.0078×
> / 1.0485×, controls 1.0022–1.0154×; A2000 primary 1.0159× / 1.0155×, controls 0.9994–0.9999×;
> identity identical; nsys `expect=PASS` on both boxes.
> **Commit**: code + fixtures `b5b260ed`, model-level test `9cf8a0d7`, docs `f46a772e` + anchor
> repoints `2af4c593`; PR [#1229](https://github.com/yusiwen/minfer/pull/1229) merged as
> `2af4c593` (rebase); the Repoint-pins bot repointed the walkthrough pins at `e54e6521`.
> **ADR**: none — a launch fusion of
> the existing split-attention arithmetic plus a config-only same-binary switch; no new op,
> format, tolerance class, default or capture state.
> **Date**: 2027-01-01. **Boxes**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver
> 580.196.11) and `nuc11btmi7` (x86_64, RTX A2000 12GB sm_86, CUDA 12.8, driver 595.112.13).
> **llama.cpp**: `ca3d5a3e1` (binary `ba18aeb9…`). **Issue**:
> [#1228](https://github.com/yusiwen/minfer/issues/1228).

## 1. Background — the pair that stayed two launches

For f16-KV, hd-128, causal `nt == 1` decode, the split-attention path launched a partial kernel
(one 32-thread block per split, 32 splits per head) and then a combine kernel (one block per head).
That is 28 partial + 28 combine = **56 launches/token** on the 28-layer Qwen3-0.6B.
[#1200](./237-attn-split-live-sibling.md) already launched only the live sibling of the dual dispatch,
and [#1185](./233-attn-output-pad40-fusion.md) moved the attention-output pad40 quantize into the
combine, but the two kernels remained separate.

The issue's prototype (a different worktree build, not part of this formal window) measured the
same shape at GB10 304.93 → 308.80 tok/s (+1.27%, +0.93% against the same binary with the fusion
off) and A2000 228.97 → 231.74 tok/s (+1.21%), with the split family −32.5% / −37.6% in nsys.
The prototype's A2000 p=896 (+2.56%) and p=1600 (+4.24%) gains were not re-measured in the formal
windows; the formal depth-2048 control is in the hybrid regime (`nkv >= 1921`) and does not take
the fused path.

## 2. Principle — the head already owns the whole reduction

Each head's 32 split partials are `pstr = 4 + 128 = 132` f32 words (max, S, and the 128 output
dims), 16,896 B for the head, small enough for static shared memory. The combine reads exactly
those 32 rows, weights each split once per head (#851) and sums in ascending split order. The
fused block is one block per head with 32 warps: warp `w` runs the shipped 1-warp body for split
`w` into the shared partial plane, a barrier makes the plane visible, and the shipped combine
body runs over the same block. The body only needs the output dims (the first 128 threads); the
rest are idle after the last barrier. The arithmetic, partial layout, ascending-split sums and
pad40 epilogue are the same code, so the output and the q8 plane are bitwise equal to the pair;
the only change is where the partials live.

The path is admitted only for the arm that can take it: `layout == F16`, `hd == 128`,
`mode == Causal`, `ATTN_REGIME_INCUMBENT` (nkv < `H4W_MIN_NKV = 1921`), and
`!MINFER_NO_ATTN_FUSE`. The hybrid regime (nkv ≥ 1921) uses the 4-warp body; the unknown-nkv
(regime 0) arm keeps both siblings; packed q8_0 and f32 KV have their own launchers; hd != 128
and windowed/non-causal modes keep the pair. No new regime or captured-graph state is introduced:
the existing `CapturedGraph::attn_regime` and its crossing re-capture own the boundary, and
`MINFER_NO_ATTN_FUSE` is a process-wide dispatch control like the other `MINFER_NO_*` switches
(the fused decision is not baked into graph construction).

## 3. Implementation

`src/cuda/kernels/attention_decode.cu`:

- `attn_split_1w_body` gains a final `float* dst_override`; the three existing call sites pass
  `nullptr`. The fused kernel passes its shared-memory slot. No change to the body's arithmetic.
- The combine kernel's body is extracted into `attn_split_combine_body(pbase, split_stride, o,
  q8, h, hd, i, nb, s_mx, s_w, s_gmx, s_S)`. The existing `gqa_attn_split_combine` calls it with
  `partial + h * pstr` and stride `nh * pstr`; the fused kernel calls the same body with the
  shared plane and stride `pstr`. The barriers, per-head max/`expf` weights, ascending-split sums
  and pad40 epilogue are verbatim.
- New `gqa_attn_split_fused` (`__launch_bounds__(ATTN_SPLITS * 32)`, grid `n_head`, one block per
  head): `s_partial[ATTN_SPLITS * (4 + 128)]`, each warp calls the incumbent body into
  `s_partial + warp * pstr`, `__syncthreads()`, then the combine body. `pstr == 132` is implied
  by `hd == 128`, the only admitted shape.
- New launcher `launch_gqa_attn_split_f16kv_fused(q, k, v, o, bound, nh, nk, hd, scale, pstr,
  q8, stream)`; row bytes are `nk * hd * 2` (f16 only).
- cuobjdump on the release binaries: 64 regs / 18,184 B shared on sm_121 and 56 regs / 17,160 B
  shared on sm_86, `LOCAL:0` (no spills) on both. The extra shared over the 16,896 B plane is
  the combine's `s_mx`/`s_w`/`s_gmx`/`s_S` and alignment.

`src/cuda/methods/attention.rs`: the FFI declaration and the dispatch condition above; the fused
branch calls the launcher and `crate::testfail::note_checked("cuda_attn_split_fused")`. All other
arms are unchanged and still reach the pair.

`src/config.rs` + `src/config/tests.rs`: `EngineConfig::no_attn_fuse` reads
`MINFER_NO_ATTN_FUSE=1`, default false; the env-spelling test and the default assertion cover it.

`src/cuda/issue162_tests/sites.rs` + `tests/fixtures/cuda_launch_sites.tsv`: the new launch site
`launch:gqa_attn_split_f16kv_fused` with its driver arm; the fixture grows **203 → 204** sites.

Tests (`src/cuda/d35_probe_tests.rs`, `src/models/qwen3/graph/tests/cuda_fused.rs`):

- `cuda::d35_probe_tests::cuda_decode_attn_split_fused_bitwise`: f16 hd-128 causal
  `gqa_attn_split_quant` at nkv 1, 5, 32, 33, 128, 257, 1920; compares `o` bits and pad40 q8
  bytes between the default and `no_attn_fuse=true` arms; asserts the launch counters (fused > 0
  only on the incumbent default, 0 on the opt-out, the dual arm at nkv = 5 and the hybrid arm at
  nkv = 1921); non-vacuity assertions on the reference output and q8 plane; the dual output and
  q8 bytes equal the incumbent pair at nkv = 5.
- `models::qwen3::graph::tests::cuda_fused::fused_decode_attn_split_matches_unfused_logits_on_cuda`:
  Qwen3-0.6B Q8_0 f16 KV, prefill + four greedy decode steps, default vs `no_attn_fuse=true`:
  logits bit-identical, argmax equal, with counter liveness and equal inputs.
- `config::tests::from_env_maps_the_documented_spellings` extended for
  `MINFER_NO_ATTN_FUSE`; the defaults test asserts the fusion is on by default.

## 4. Verification

### 4.1 Formal GB10 window

Fixture [`scripts/bench_cells/1228-attn-split-fused-gb10.toml`](../../scripts/bench_cells/1228-attn-split-fused-gb10.toml);
GB10, f16 KV, `n_ctx = 4096`, `tg128` from an empty KV context, 3 reps × 5 strict alternating
rounds, page cache evicted before the window; `--strict-bars`. Baseline = master `904c5a83905c8a0a6148ce6cfd6bf329d57ddd69`
(binary `/home/yusiwen/.cache/minfer/1228/bin/minfer-base`, sha256 `daff87f3…`), candidate = this
branch (binary `…/minfer-cand`, sha256 `a21fba0f…`), same-window llama.cpp `ca3d5a3e1`
(binary `ba18aeb9…`). Every cell reports **zero** skipped optional planes.

| cell | baseline tok/s | candidate tok/s | candidate/baseline | llama tok/s | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3-0.6B Q8_0** `tg128` (primary) | 311.99 | **315.68** | **1.0118×** | 301.08 | **1.0485×** | ≥1.006 / ≥1.00 **PASS** |
| Qwen3-0.6B Q8_0 `tg128` same-binary unfused | 313.23 | **315.68** | **1.0078×** | — | — | ≥1.004 **PASS** |
| Qwen3-0.6B Q4_K_M `tg128` | 427.24 | 433.83 | 1.0154× | — | — | ≥0.995 **PASS** |
| Qwen2.5-0.5B Q4_K_M `tg128` (hd 64) | 441.45 | 444.05 | 1.0059× | — | — | ≥0.995 **PASS** |
| Qwen3-0.6B Q8_0 `pp512` (prefill) | 29,408.43 | 29,473.33 | 1.0022× | — | — | ≥0.995 **PASS** |
| Qwen3-0.6B Q8_0 depth-2048 `tg128` (hybrid) | 231.77 | 232.32 | 1.0024× | — | — | ≥0.995 **PASS** |
| Qwen3-0.6B Q8_0 `tg128` packed q8_0 KV | 301.66 | 302.54 | 1.0029× | — | — | ≥0.995 **PASS** |

The primary's per-round candidate range is 314.79–315.97 vs baseline 311.13–312.16, unfused
312.43–313.99 and llama 300.68–301.68: every primary bar is range-separated. The Q4_K_M control
is the second fused-path cell and moves with the primary. The hd-64, prefill, depth-2048 (hybrid)
and packed q8_0-KV controls do not take the fusion and sit at 1.0022–1.0059×; their prefill
comparison is not separated, as expected for a decode-only change. **All nine GB10 bars pass.**

Memory: primary Qwen3-0.6B Q8_0 admits 253 optional planes (56 `q80_p32` + 197 `q80_pad48`) on
both arms, `used_bytes` **1,049,952,256 B** on both (raw 945,446,912 B); the Q4_K_M control admits
367 and the hd-64 control 73. No skipped plane in any round.

Identity (three arms, `seed = 42`): 134 prompt tokens → output sha256
`04c38178e0ef34caf24ed4bcc7cca5bd1ef7a455df49c6547a9d483da073649e`; 1,912 prompt tokens → output
sha256 `6c1e7fd17082a2f52319a5bc60fa1ad7b8f870846d9745b6d610beac7a13da69`; baseline, candidate and
`MINFER_NO_ATTN_FUSE=1` are identical on both prompts. The long prompt crosses nkv = 1921 at token
9 and forces the existing regime re-capture.

### 4.2 Formal A2000 window

Fixture [`scripts/bench_cells/1228-attn-split-fused-a2000.toml`](../../scripts/bench_cells/1228-attn-split-fused-a2000.toml):
RTX A2000 12GB sm_86, CUDA 12.8, f16 KV, `n_ctx = 4096`, 3 rounds × 3 reps, `--strict-bars`;
baseline master `904c5a83` (`/tmp/minfer-a2000-base`, sha256 `27ea2687…`), candidate this branch
(`/tmp/minfer-a2000-attn`, sha256 `00acb427…`). The fixture has no llama arm (the README rows stay
GB10 numbers).

| cell | baseline tok/s | candidate tok/s | candidate/baseline | bar |
|---|---:|---:|---:|---|
| **Qwen3-0.6B Q8_0** `tg128` (primary) | 227.06 | **230.66** | **1.0159×** | ≥1.006 **PASS** |
| Qwen3-0.6B Q8_0 `tg128` same-binary unfused | 227.15 | **230.66** | **1.0155×** | ≥1.004 **PASS** |
| Qwen2.5-0.5B Q4_K_M `tg128` (hd 64) | 343.40 | 343.19 | 0.9994× | ≥0.995 **PASS** |
| Qwen3-0.6B Q8_0 `pp512` (prefill) | 14,108.91 | 14,107.98 | 0.9999× | ≥0.995 **PASS** |

The primary per-round ranges are baseline 226.83–228.96, candidate 229.79–231.14 and unfused
226.45–227.32; both primary bars are range-separated. Controls are not separated and pass their
floors. **All five A2000 bars pass.** Zero optional planes skipped: primary 253 admitted,
`used_bytes` 1,049,952,256 B both arms; hd-64 61, prefill 253.

Identity: 134 prompt tokens → `04c38178…`; 1,912 prompt tokens → `d44d624c8265767cd66ec7a80b8f1f3164e858e2afd8ba6ce81fa780dc30e4cb`;
baseline, candidate and unfused are identical on both. The long-prompt hash differs from GB10's
`6c1e7fd1…` (the two boxes' baselines differ too, a pre-existing box-to-box numerical
difference, not a fusion effect); each box's three arms agree bit for bit. nsys on the A2000 is
the same census as §4.3: 9,758 → 8,806 launches.

### 4.3 nsys census

Fixture nsys cases: `--cuda-graph-trace=node`, `bench -p 0 -n 16 -r 1`, 34 forwards, f16 KV.
Family regexes strip the leading `void ` and select the incumbent f16 partial, the combine, and
the fused kernel. Both boxes report identical counts:

| binary | partial | combine | fused | total kernel launches |
|---|---:|---:|---:|---:|
| baseline | 952 | 952 | 0 | 9,758 |
| candidate | 0 | 0 | 952 | 8,806 |

The candidate replaces exactly the 952 partial + 952 combine launches across the 34 forwards with
952 fused launches: 28 launches/token on the 28-layer model. Every `expect` entry passes on both
boxes; the other paths' launches are unchanged.

### 4.4 Tests, mutations, suites and real-model gates

- **New tests**: `cuda_decode_attn_split_fused_bitwise` (kernel parity, dispatch/regime gate) and
  `fused_decode_attn_split_matches_unfused_logits_on_cuda` (model-level logits identity). The env
  mapping test is extended, not new. Both new tests pass 1/0.
- **Mutation M1** (reverse the fused kernel's split slot: `s_partial + (ATTN_SPLITS - 1 - warp) *
  pstr`): `cuda_decode_attn_split_fused_bitwise` **FAILED 0/1** at nkv = 5, "fused attention o
  not bit-identical to the pair" (`d35_probe_tests.rs:861`), exit 101.
- **Mutation M2a** (drop the `!config.no_attn_fuse` guard): the parity test **FAILED 0/1** at
  nkv = 1, "the no_attn_fuse arm took the fused launch" (`d35_probe_tests.rs:829`), exit 101.
- **Mutation M2b** (drop the `regime == ATTN_REGIME_INCUMBENT` guard): the parity test **FAILED
  0/1** at the dual/unknown-nkv arm, "the dual/unknown-nkv arm took the fused launch"
  (`d35_probe_tests.rs:903`), exit 101.
- Restored; parity and model-level tests re-ran **1/0** each. Logs
  `~/.cache/minfer/1228/logs/mut{1,2,3}.log` and `mut-restore{1,2}.log`.
- **GB10 CUDA suite** (`scripts/cuda_test.sh --no-fail-fast`): engine lib **756 / 0 / 23**, all
  targets **970 / 0 / 64** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6 unchanged), exit 0.
  `MINFER_TEST_ISSUE162=1`: **5 / 0** with **204 / 204** launch sites;
  `check_cuda_launch_returns.py --check-fixture tests/fixtures/cuda_launch_sites.tsv` reports
  every one of the 204 `<<<` sites names itself and reads its error.
- **A2000 CUDA suite** (same command, A2000 pinned): engine lib **758 / 0 / 24**, all targets
  **972 / 0 / 65** (CLI bin and integration unchanged), exit 0. A2000's
  `MINFER_TEST_ISSUE162=1` is not claimed: it fails on the pre-existing #1129 (CUDA 12.8 returns
  `cudaErrorInvalidConfiguration` where the tests expect `cudaErrorInvalidValue`).
- **Real-model gates** (`FEATURES=cuda PARALLEL=0 scripts/real_model_gates.sh` and the
  Qwen3-0.6B Q8_0 override): **35 / 0** on the default 0.5B and **35 / 0** on the override, on
  both GB10 and A2000.
- **CPU suite** (`cargo test --release`): unit **744 / 0 / 49** (lib 576 + CLI bin 168) and
  integration **46 / 0 / 6**, exit 0.
- Formatting: `cargo fmt --all -- --check` clean; the release binaries' resource usage from
  `cuobjdump` is in §3.

## 5. Results and README refresh

The README Qwen3-0.6B Q8_0 row moves from **304.9 tok/s / 1.048× (llama 290.8)** to **315.7
tok/s / 1.048× (llama 301.1)**; the same-window ratio is 1.0485× and the same-binary fused gain
is 1.0078×. The displayed ratio is unchanged because the same-window llama moved as well; the
primary A/B baseline is the meaningful 311.99 → 315.68 = 1.0118×. The prefill column and
`Weights+planes` (1.86 GiB) are untouched, and the README decode range stays **1.007–1.165×**.
`docs/PERFORMANCE.md` carries the new window note, source table link and row history; the SVG
marker stays at 1.048× and its source list gains record 245. The decode campaign ledger, record
index and SUMMARY gain the new record; the walkthrough include range, anchors and verification
pin are re-pointed to the new combine body and the code/test commits.

## 6. Rejected alternative and lessons

**Rejected before this PR (not landed):** folding the decode residual add into the preceding
Q8_0 matmul epilogue instead of the landed #1189 add+rms fusion. A prototype measured only
+0.14–0.32 % end-to-end (norm work 117.6 → 106.0–107.3 µs/token against a p32 epilogue cost of
0–8 µs/token), below the 1.005 gate; #1189's upper bound of ~12 µs/token (0.37 % at the 1024-wide
rows) predicted the small ceiling. The landed path remains `add_rms_norm_quant_pad40`.

Lessons:

1. **When two kernels already exchange a head-sized plane, shared memory can delete the
   round trip.** The 32 partials were 16.9 KB per head and the combine was one block per head;
   the fused block is the existing 32-warp shape, not a new geometry.
2. **Share the body, not a copy.** Extracting `attn_split_combine_body` makes the parity
   structural; the mutation evidence then belongs to the dispatch guards and the partial layout,
   which are the parts that can drift.
3. **The primary and the same-binary bar answer different questions.** The primary includes the
   shared-body extraction (and the machine's drift); the same-binary fused-vs-unfused measurement
   isolates the new launch. Both were pre-registered and both pass.
4. **A ratio can stay put while the A/B gain is real.** The Qwen3-0.6B Q8_0 row's llama.cpp ratio
   remained 1.048×, but the same-window baseline improved 311.99 → 315.68 tok/s; read the
   same-window pair, not only the rounded ratio.
