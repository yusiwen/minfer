# 239 · #1201 — host nkv regime on the packed q8_0-KV decode split attention (only the live sibling launches)

> **Result**: #1200's host nkv regime covered the f16 hd-128 decode launcher only. The packed
> q8_0-KV launcher (`launch_gqa_attn_split_q8_0`) also launches **both** partial kernels for
> `hd == 128` — the 1-warp `gqa_attn_split_partial<KV_LAYOUT_Q8_0,…>` with `rpw_gate = H4W_MIN_RPW`
> and, since #848, the 4-warp `gqa_attn_split_partial_hybrid_q8_0<…>` — and both self-gate on
> `positions[0]` (`rpw = ceil(ceil(nkv / 32) / 4)`; the packed hybrid is live iff `nkv >= 1921`), so
> one launch per layer is always idle. #1201 extends the regime to the packed launcher: at
> `hd == 128` regime 1 launches only the packed 1-warp incumbent (its `rpw_gate` dropped to 0, the
> host having proved `rpw < 16`), regime 2 only the packed hybrid, and regime 0 keeps the dual
> self-gating launch; every other head dim and any value other than 1/2 keeps today's launch.
> `CudaBackend::decode_attn_regime` no longer excludes `KV_LAYOUT_Q8_0` (still causal `hd == 128`),
> so the captured-graph identity (`CapturedGraph::attn_regime` + `graph_replay_step`) covers the
> packed path with no new state. The live kernel is the same instantiation the dual launch ran —
> the other sibling self-gates out at that nkv — so outputs stay **bitwise identical** to the
> pre-#1201 dual launch; the two packed siblings are different warp geometries and can differ
> bitwise from each other (the parity gate pins `live == dual`; mutation M1 shows a stale regime-1
> capture replayed past 1921 diverging). **Launch census** (34 decode forwards, `MINFER_CACHE_TYPE=q8_0`): the packed hybrid
> family drops **952 → 0** on both Qwen3-0.6B models; the packed 1-warp family is unchanged (952);
> total launches Qwen3-0.6B Q8_0 **13,566 → 12,614** and Qwen3-0.6B Q4_K_M **15,470 → 14,518**;
> long context `bench -p 2048 -n 8 -r 1` **8,661 → 8,213** (packed hybrid 448 unchanged, packed
> 1-warp 448 → **0**); the hd-64 control (0.5B) is unchanged. Clean-window GB10 A/B (8 cells, 5
> alternating rounds × 3 reps, `n_ctx 4096`, zero optional-plane skips): **Qwen3-0.6B Q8_0 tg128
> 296.17 → 298.24 tok/s = 1.0070×** (bar ≥ 1.004), **Qwen3-0.6B Q4_K_M tg128 388.70 → 393.26 =
> 1.0117×** (≥ 1.004), **Qwen3-0.6B Q8_0 depth-2048 241.20 → 243.15 = 1.0081×** (≥ 1.002);
> Qwen2.5-7B Q8_0 q8_0-KV 1.0052×; f16 controls 1.0002× / 1.0006×, 0.5B q8_0-KV 1.0004×, `pp512`
> 1.0009× — all 8 pre-registered bars PASS; the 1,912-token crossing identity is identical through
> the packed re-capture (`6e5c6cbd…`). New tests
> `cuda_attn_split_regime_q8_0_matches_dual_and_picks_the_live_sibling` and
> `cuda_attn_regime_recaptures_across_h4w_threshold_q8_0`; mutations M1–M2 red in the gates, M3 red in the census. **Commit**: PR [#1207](https://github.com/yusiwen/minfer/pull/1207) merged as `418c70b5` (rebase): code + tests `cffaaf5c`, fixture `ce948f3d`, docs `80a4b00c` + anchor fix `418c70b5`.
> **ADR**: none — the launch selection
> is host-side, the live launch is the kernel the dual launch would have run, and no format,
> op, default or capability changes. **Date**: 2026-12-30. **Box**: `dgxspark` (aarch64, GB10
> sm_121, CUDA 13.0) for the censuses, A/B, nsys and suites; `nuc11btmi7` (x86_64, RTX A2000 12 GB
> sm_86, CUDA 12.8.93) for the A2000 suite. **llama.cpp**: `ca3d5a3e1`. **Issue**:
> [#1201](https://github.com/yusiwen/minfer/issues/1201); follow-up to
> [#1200](https://github.com/yusiwen/minfer/issues/1200) (record [237](./237-attn-split-live-sibling.md)),
> [#848](https://github.com/yusiwen/minfer/issues/848) (record [222](./222-hd128-packed-hybrid.md)).
>
> [← 238 · the #862 window bound as one scalar](./238-plane-rows-hint-key.md) · [Index](./index.md)

## 1. Background — the same idle launch in the packed launcher

Record [237](./237-attn-split-live-sibling.md) (#1200) added the host nkv regime for the **f16**
`hd == 128` decode split attention. The host knows `nkv` at `nt == 1` causal decode from the #862
positions bound (`max(position) + 1`) and launches only the live sibling of the D3-4 L1 dual
dispatch. The **packed q8_0-KV** launcher (`launch_gqa_attn_split_q8_0`) runs the same dual form:
since #848 it launches the 1-warp `gqa_attn_split_partial<KV_LAYOUT_Q8_0,…>` (with `rpw_gate =
H4W_MIN_RPW`) and the 4-warp `gqa_attn_split_partial_hybrid_q8_0<…>`, and each re-reads
`positions[0]` on every replay to self-gate on `rpw = ceil(ceil(nkv / 32) / 4) >= 16`. q8_0 KV is
opt-in (record [223](./223-q8-0-kv-stays-opt-in.md)), so #1200 left the packed launcher alone and
filed #1201. The census shows the same idle launch there: **952 packed-hybrid launches** (28 per
token, 910.6 µs over 34 forwards ≈ 26.8 µs/token) on Qwen3-0.6B Q8_0, 952 on Qwen3-0.6B Q4_K_M,
and 448 at `bench -p 2048 -n 8 -r 1`.

Two facts make the change small and safe. The regime plumbing (`regime` on `CudaState::
gqa_attn_split(_quant)`, `CapturedGraph::attn_regime`, `attn_regime_captured_ok` in
`graph_replay_step`) already exists. The launch selection cannot move a bit from the pre-#1201
output: the regime launches the kernel the dual launch would have computed with, because the other
sibling self-gates out at that nkv (the 1-warp body at `rpw >= 16`, the hybrid below it).

## 2. Design and implementation

- **`src/cuda/kernels/attention_decode.cu`** — `launch_gqa_attn_split_q8_0` takes `int regime`
  before `stream`. Under `hd == 128`: `r = (regime == 1 || regime == 2) ? regime : 0`;
  `want_incumbent = (r != 2)`, `want_hybrid = (r != 1)`, and `gate = (r == 0) ? H4W_MIN_RPW : 0`
  for the 1-warp launches; the three window modes' 1-warp variants run only under
  `want_incumbent` and the packed-hybrid block only under `hd == 128 && want_hybrid`. Every other
  head dim keeps `r = 0`, `gate = 0` and the single 1-warp launch. No kernel, launch site or
  arithmetic changed: the live instantiation is the same one the dual launch ran; the two dead
  launches are removed from the recorded set.
- **`src/cuda/methods/attention.rs`** — the FFI declaration gains `regime: i32`,
  `gqa_attn_split_once` passes it to the packed launcher (the f16/f32 arms are unchanged); the
  regime doc comments now name both layouts. `src/cuda/issue162_tests/sites.rs`'s two direct
  launcher calls pass `0` (dual).
- **`src/graph/cuda_backend.rs`** — `decode_attn_regime` accepts `KV_LAYOUT_F16` **or**
  `KV_LAYOUT_Q8_0` (still `hd == 128`, causal only; f32 and explicit windows stay regime 0). The
  capture identity is the existing `CapturedGraph::attn_regime` field: the `nt == 1` branch already
  accumulates `capture_attn_regime` and `graph_replay_step` already refuses a capture whose
  constraint no longer matches the positions bound — so a packed capture made below 1921 drops and
  re-captures above it (and back), exactly as f16 does.
- **`tests/fixtures/cuda_launch_sites.tsv`** — regenerated: 203 sites, only line shifts in the
  packed launcher.

**The bitwise property.** What must stay bitwise is the **live** launch: each regime selects the
kernel the dual launch would have computed with (the other sibling self-gates out at that nkv, and
the skipped launch never wrote partials), so the parity gate asserts `live == dual` at every nkv and
the crossing gate asserts every step equals the graphs-disabled reference. The two siblings are
**different warp geometries**: the 1-warp body walks 4-row windows, and the hybrid splits each split
into four ~16-row warp stripes merged in shared memory. So `incumbent-only == hybrid-only` is not
a general identity. The pre-registration assumed it, and the parity fixture measured `incumbent-only
== hybrid-only == dual` at 1921/2048/4095, but mutation M1 (a stale regime-1 capture replayed at
nkv 1921) diverges bitwise from the hybrid reference; the general claim was withdrawn from the
parity gate, whose contract is `live == dual`. The regime therefore moves the launch set only. The
capture-invalidation gate guards the performance contract and the downward-crossing hazard (a
hybrid-only capture replayed below 1921 self-gates and would leave stale partials).

## 3. Launch census — the bar

Decode censuses, `bench -p 0 -n 16 -r 1 --n-ctx 4096`, `MINFER_BENCH_WARMUP_MS=0`,
`MINFER_CACHE_TYPE=q8_0`, 34 forwards; baseline = master `e3cebbe0` binary `e7f3f11b…`, candidate =
this branch's binary `efb768f3…`; all four fixture cases `expect=PASS`:

| model | packed hybrid launches | packed 1-warp launches | combine | total launches | saved / token |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 952 → **0** | 952 → 952 | 952 → 952 | 13,566 → **12,614** | **28** |
| Qwen3-0.6B Q4_K_M | 952 → **0** | 952 → 952 | 952 → 952 | 15,470 → **14,518** | **28** |

Every other family count is unchanged in both cases (the fixture pins `q8_0_q8_mmvq` 1,938,
`q8_0_p32_q8_mmvq` 1,904, `add_rms_norm_quant_pad40` 1,904, `rms_norm_f32` 1,904,
`swiglu_quant_pad40` 952, `attn_rope_store_q8_0` 952/476, `quantize_q8_0_pad40` 952/476,
`store_kv_q8_0` 952, `rope_f32` 952 and the Q4_K/Q6_K MMVQ families on Q4_K_M). The 0.5B hd-64
control has no dual dispatch to remove (covered in the e2e window).

**Long-context census** (direct `nsys profile -t cuda --cuda-graph-trace=node` on
`bench -p 2048 -n 8 -r 1 --n-ctx 4096`, `MINFER_CACHE_TYPE=q8_0`, Qwen3-0.6B Q8_0; files
`~/.cache/minfer/1201/nsys/{base,cand}-06bq80-long2048.kernels.csv`): baseline total **8,661**
(packed hybrid 448, packed 1-warp 448, combine 448); candidate total **8,213** (packed hybrid 448,
packed 1-warp **0**, combine 448). At `nkv >= 1921` the hybrid is the live kernel and the removed
launch is the 1-warp incumbent (380.4 µs over the 448 idle launches).

## 4. Formal GB10 A/B and identity

Clean window (`~/.cache/minfer/1201/bench-gb10-final/`, 13:49:11–14:05:46, page cache dropped, GPU
idle; baseline = master `e3cebbe0` binary `e7f3f11b…`; candidate = this branch's binary
`efb768f3…`; 5 alternating rounds × 3 reps, `n_ctx 4096`, zero optional-plane skips):

| cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 tg128 q8_0 KV (primary) | 296.17 | 298.24 | **1.0070×** | 291.92 | 1.0217× |
| Qwen3-0.6B Q4_K_M tg128 q8_0 KV (primary) | 388.70 | 393.26 | **1.0117×** | 365.37 | 1.0763× |
| Qwen3-0.6B Q8_0 depth-2048 q8_0 KV (long context) | 241.20 | 243.15 | **1.0081×** | 225.55 | 1.0780× |
| Qwen2.5-7B Q8_0 tg128 q8_0 KV | 30.99 | 31.15 | 1.0052× | 30.98 | 1.0053× |
| Qwen3-0.6B Q8_0 tg128 f16 KV (default-path control) | 304.89 | 304.94 | 1.0002× | 290.84 | 1.0485× |
| Qwen3-0.6B Q4_K_M tg128 f16 KV (default-path control) | 412.96 | 413.21 | 1.0006× | 364.48 | 1.1337× |
| Qwen2.5-0.5B Q4_K_M tg128 q8_0 KV (hd-64 control) | 428.97 | 429.15 | 1.0004× | 390.83 | 1.0980× |
| Qwen3-0.6B Q8_0 pp512 q8_0 KV (prefill control) | 27,155.75 | 27,180.57 | 1.0009× | 24,509.41 | 1.1090× |

Bar verdicts: the three pre-registered gain bars were Q8_0 tg128 ≥ 1.004, Q4_K_M tg128 ≥ 1.004 and
depth-2048 ≥ 1.002. The five non-regression floors were ≥ 0.995. All eight **PASS**, and the gain
cells' per-round ratios stayed above their bars every round: Q8_0 1.0051–1.0089, Q4_K_M
1.0094–1.0146, depth-2048 1.0031–1.0100. Planes admitted 253/367/253/253/367/394/73/253, zero
skips. The two 0.6B f16-KV cells are the default-path controls; their values refresh the README's
Qwen3-0.6B rows (record 239's window). The packed-KV gains are on the opt-in path and are not in
the default-env table.

**Greedy identity** (`.../identity/`): `gb10-1201-06b-q80-1912x40-identity-1201` — Qwen3-0.6B Q8_0,
`MINFER_CACHE_TYPE=q8_0`, prompt `tests/fixtures/bench/identity-1900.txt` (sha256 `8033bb7d…`,
1,912 tokens), 40 greedy tokens — is **identical** across baseline, candidate and candidate
`MINFER_NO_CUDA_GRAPH=1` (sha256 `6e5c6cbd465b4985f37529d7876faff4a170d936042e96554e6bc757ab3f9913`,
1,912 prompt tokens). Its decode crosses `nkv` 1921 at token 9 with a packed regime-1 capture, so
the packed re-capture path runs mid-generation.

## 5. Verification — tests, mutations, suites, A2000

- **New tests** (both device, 1 / 0 on GB10 and A2000):
  - `cuda_attn_split_regime_q8_0_matches_dual_and_picks_the_live_sibling` — nkv 2/1920/1921/2048/4095,
    direct regimes 0/1/2 through `gqa_attn_split` with `KV_LAYOUT_Q8_0`, the live regime bitwise
    equal to the dual launch at every nkv, every regime within 1e-4 of the CPU reference over the
    dequantized stored cells, the node dispatch from the positions hint, and `decode_attn_regime`
    returning dual for a windowed node and `hd != 128`. It does **not** assert
    `incumbent-only == hybrid-only`: M1 showed the packed siblings can differ bitwise, so the first
    version's fixture-specific assertion was narrowed to the `live == dual` contract (the code
    commit was amended (merged as `cffaaf5c`); the suites below were re-run on the amended head, whose
    non-test source is unchanged).
  - `cuda_attn_regime_recaptures_across_h4w_threshold_q8_0` — the real `GraphAllocator` +
    `BackendScheduler` path (Q8_0 KV, `KvFormat::Q8_0` pair pre-filled with the host q8_0 packer),
    poses 1899–1902 / 1920–1923; asserts the captured-regime trace `[0] → [0,1] → [0] → [0,2]` and
    every step bitwise equal to the graphs-disabled reference.
  - `cuda_q8_0_hd128_long_context_hybrid_parity` (#848) and the four #1200 regime gates stay green;
    all 14 tests in the attention module pass.
- **Mutations** (`~/.cache/minfer/1201/logs/mutations.log`, `mut-m1.log` … `mut-m3*.log`): M1
  removes the replay regime check (`attn_regime_ok = true`) → the packed crossing gate fails at pos
  1920 on the output assertion (`pos 1920: packed candidate output diverged from the dual-launch
  reference`: the stale regime-1 capture replays the 1-warp path at nkv 1921 against the hybrid
  reference); M2 makes `decode_attn_regime` always return dual → both new gates fail (`nkv=3:
  packed hint 3 mapped to the wrong regime`, and the allocator trace `(1901, [0,0])` vs `(1901,
  [0,1])`); M3 makes the packed launcher ignore the regime (`r = 0`) → both output gates stay
  **green** (they pin the live launch, and `r = 0` is the pre-change dual launch) while the
  **census** catches it: the rebuilt q8_0-KV census keeps **952** packed-hybrid launches and
  **13,566** total instead of 0 / 12,614. Restored source is clean; a fresh rebuild differs from the
  tested candidate binary only in the nvcc temp filename embedded in `ops_misc` and the ELF
  build-id (102 of 78,820,032 bytes), so the clean window, censuses and identity remain tied to
  binary `efb768f3…`.
- **Suites**: GB10 CUDA `scripts/cuda_test.sh --no-fail-fast` engine lib **751 / 0 / 23**, all
  targets **965 / 0 / 64** (re-run on the amended head: `~/.cache/minfer/1201/logs/gb10-reverify.log`,
  `cuda-test-gb10-fixed.log`, attention-module 14 tests); A2000 (nuc11, CUDA 12.8.93, A2000 UUID
  pinned) engine lib **753 / 0 / 24**, all targets **967 / 0 / 65** (`a2000b-logs/`); real-model
  gates **35 / 0** on both the 0.5B and Qwen3-0.6B Q8_0 configs on both boxes; on GB10
  `MINFER_TEST_ISSUE162=1` **5 / 0** and **203 / 203** sites, `compute-sanitizer --tool memcheck` on
  the two new gates (1 / 0 each) **2/0** with 0 errors; non-CUDA `cargo check`, `rustfmt` 1.97.1,
  dead-code oracles cpu/cuda, `git diff --check` clean; A2000 clean-build binary `126af7af…` on the
  pre-amendment head (`~/.cache/minfer/1201/a2000-logs/`) and `4c6b72f6…` clean rebuild on the
  amended head (`a2000b-logs/`), with one test-profile warning from the new test's copied `masks`
  closure (`unused variable: count`, the same pattern as #1200's A2000 log) — no non-test warnings
  and no engine warnings from the changed files.
- **Docs**: all doc gates green (links, hashes, line anchors 0 missing, counts, includes, copies,
  citations, pins, anchor drift 0 stale, status, baselines, book build/links/coverage, figures
  `--strict`, ADR, env vars, support matrix, dead code oracle, source layout, `git diff --check`);
  shifted anchors repointed; the walkthrough pins moved to the merged code commit.

## 6. README refresh, ledger and scope

Two README decode cells refresh from this window's same-protocol f16-KV controls: Qwen3-0.6B Q8_0
(304.9 tok/s, 1.048× llama) and Qwen3-0.6B Q4_K_M (413.2 tok/s, 1.134× llama). The SVG is
regenerated and rendered, and the README narrative/window list gain the record-239 paragraph
(fourteen GB10 windows; six opt-in q8_0-KV cells + two default-path controls). `SUMMARY.md` and
`cuda_optimization_steps/index.md`; `CUDA_OPTIMIZATION.md` §0 row `D3-4 L1c` and the D3-4 L1b
wording; `CUDA-BACKEND-DESIGN.md` gained the dispatch row and §4.8 capture identity;
`COMPUTE-GRAPH-DESIGN.md` gained the capture identity line; walkthrough 15 (#1200/#1202 paragraph
extended to the packed launcher); `TEST-BASELINES.md` + `scripts/test-baselines.toml` (GB10
751/965, A2000 753/967, 203 sites). The #1157 branch record was renumbered 239 → 240 (branch
`fix/1157-c4-pre-divergence`, record
240) before this record took 239.

## 7. Follow-ups and lessons

- **#1201 closed** by this record; #1200's regime now covers both hd-128 decode layouts (f16 and
  packed q8_0). **#1197** (Repoint-pins checkout gap) stays open as a tooling bug — this merge keeps
  the branch alive for the bot as in record 238.
- **The canaries are the live-launch contract, the re-capture trace and the census — not a
  sibling inequality.** #1200's f16 gate used `incumbent-only != dual` above the boundary as its
  non-vacuity canary. The packed pre-registration assumed the hybrid was a bitwise re-geometry of
  the 1-warp body, and the parity fixture even measured the siblings equal. Mutation M1 showed that
  was fixture-specific: the two siblings are different warp geometries, and a stale regime-1
  capture replayed at nkv 1921 diverges from the hybrid reference. The honest invariant is
  `live == dual` (the skipped sibling self-gated out of the dual launch, so the live launch is the
  same kernel); the crossing gate catches a wrong re-capture and the launch census catches a
  launcher that ignores the regime (M3). Lesson: pin the contract the code guarantees, and let the
  canary be the observable that actually moves.
- **Reuse the capture identity, do not grow it.** Because #1200 put the regime constraint on the
  `nt == 1` Attn node and in `graph_replay_step`'s check, the packed layout needed only the
  `decode_attn_regime` layout gate widened; no new capture field, replay branch or replay-time
  condition was added.
- **One launcher, one regime contract.** The f16 and packed launchers now take the same `regime`
  argument and the same `want_incumbent` / `want_hybrid` / `gate` shape; `hd != 128` and unknown
  values fall back to the dual launch everywhere.
- Open items unchanged: #1201 closed; #1193 (Qwen2 `cells` precreate, blocked by the #678 MacBook
  gate), #1135/#1142 (Qwen3 Q8_0 remaining gap), #1151 (`od = 1024` residual), #1170 (A2000 7B
  prefill), #1157 (fix verified on branch `fix/1157-c4-pre-divergence` / record 240;
  PR held for the #678 MacBook record), #1179, #1153/#856 (Metal), #1112, #1197.

<- [238 · the #862 window bound as one scalar](./238-plane-rows-hint-key.md) · [Index](./index.md) · [CUDA optimization ledger](../CUDA_OPTIMIZATION.md)
