# 232 · #1182 — decode `rms_norm_quant_pad40`: one fused write+quantize pass, block sized to the hidden dim

> **Result**: `rms_norm_quant_pad40` — the decode RMSNorm + pad40 Q8_0 producer before every QKV and
> FFN matmul group (57 launches/token on Qwen3-0.6B Q8_0; 149–155 µs/token = 4.6–4.8 % of the
> decode kernel time) — ran as a two-phase kernel: warp 0 reduced, 128 threads wrote `y` and hit a
> second `__syncthreads`, then the epilogue re-read `y` and quantized **one whole 32-element block
> per thread** (at hidden 1024 only 32 of 128 threads worked; at 5120 the 160 blocks needed two
> waves). It is now **one pass**: eight adjacent lanes hold one 32-element block (four `y` values =
> one `float4` each), write `y`, take the block `amax` with three `fmaxf` `__shfl_xor_sync` steps,
> pack their four bytes and reduce the block's 32 q values with three integer `shfl_xor` steps —
> no second barrier, no `y` re-read — and the launcher sizes the block to the hidden dim
> (`896/1024→256`, `1536→384`, `2048→512`, `2560→640`, `3072→768`, `3584→896`, `4096→1024`,
> `5120→640` in two passes; floor 256, cap 1024). The reduction order, `rsqrtf` expression, `y`
> expression, element-local `rintf`/clamp, q8 layout and exact int sum are the shipped ones, so
> **`y` f32 bits and q8 bytes are bit-identical** at every hidden size from 64 to 5120 (new parity
> gate over 11 dims + n = 3 rows; it adds `d = 64/96`, `896..4096` and the two-pass `5120` to the
> existing `d = 5120` gate) and the 0.6B/0.5B greedy identities are byte-identical across baseline,
> candidate and `MINFER_NO_DECODE_A_FUSE=1`. Microbenchmark (57-launch graph replay, GB10): hidden
> 1024 **110.54 → 80.20 µs/token (−27.4 %)**, 5120 **232.32 → 159.18 (−31.5 %)**, every dim
> −13..−32 %. Formal clean-window GB10 A/B (5 alternating rounds × 3 reps, f16 KV, `n_ctx 4096`,
> zero optional-plane skips): primary Qwen3-0.6B Q8_0 `tg128` **294.16 → 298.05 tok/s = 1.0132×
> baseline** (bar ≥ 1.005 **PASS**, per-round range 1.0117–1.0163×; **1.0218× llama** in the same
> window); 0.5B Q8_0 **1.0116×**; controls 7B Q8_0 **1.0036×**, 8B Q8_0 **1.0000×**, 14B Q4_K_M
> **1.0073×** (bar ≥ 0.995, all PASS); nsys decode census keeps **13,566 launches / 34 forwards**
> (399/token; `rms_norm_quant_pad40` 1,938 = 57/token) and cuts the family **154.60 → 106.85
> µs/token** (−30.9 %) and total kernel time **3.2446 → 3.1921 ms/token** (−1.62 %). No new launch
> site (201), no new `MINFER_*` knob, no ADR. The four README decode rows the window covers are
> refreshed; the four refreshed rows' same-window llama medians are lower than their prior
> windows' (the ratio is same-window as always — §6).
> **Commit**: PR [#1183](https://github.com/yusiwen/minfer/pull/1183) merged as `ac15f87a` (rebase):
> code + tests + fixture `9bb38d5f`, docs `ac15f87a`. **ADR**: none — a kernel body
> and its launch geometry; no format, op, contract or default change (the fused producer and its
> `MINFER_NO_DECODE_A_FUSE` opt-out already existed from D3-5 1a). **Date**: 2026-12-29.
> **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) for the microbench, A/B, nsys and suites;
> `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8.93) for the A2000 suite. **llama.cpp**:
> `ca3d5a3e1`. **Issue**: [#1182](https://github.com/yusiwen/minfer/issues/1182).

## 1. Background — the largest non-weight kernel in the Qwen3-0.6B Q8_0 decode census

The #1108/#1115-era census (`~/.cache/minfer/q80-census/`, 34 forwards, `nsys --cuda-graph-trace=node`)
puts Qwen3-0.6B Q8_0 decode at **399 launches / 3.2226 ms kernel time per token**. Weight kernels
are 84.7 % (`q8_0_q8_mmvq` 2,047.6 µs + `q8_0_p32_q8_mmvq` 682.1 µs). The largest non-weight family
is `rms_norm_quant_pad40`: **57 launches/token** (28 layers × 2 + final norm), **149.24 µs/token**
(2.618 µs/launch, 4.6 %). Its two-phase 128-thread body left time on the table in three places.
The reduction uses only warp 0, so warps 1–3 sit idle at the barrier. The epilogue quantizes whole
32-element blocks, one per thread, by re-reading `y`; at hidden 1024 only 32 of 128 threads work,
and at 5120 the 160 blocks run as 128 + 32. The second barrier plus the `y` re-read also cost a
round trip through L1. The decode side is otherwise bitwise-bound: the warp-0 reduction order is
part of the shipped parity contract, so the lever is the epilogue and the launch geometry, not the
summation order.

## 2. Microbenchmark — 57-launch graph replay, every variant bitwise

Harness: `~/.cache/minfer/rnq/microbench3.cu` (standalone, CUDA 13.0, sm_121 on GB10). It replays
a captured graph of 57 launches (200 replays; two runs agree) and reproduces the shipped kernel
verbatim. It compares every variant's `y` and pad40 bytes against the standalone
`rms_norm_f32` + `quantize_pad40` path (memcmp).

| hidden `d` | model | shipped µs/token | fused µs/token | Δ | Δ % | width |
|---:|---|---:|---:|---:|---:|---:|
| 64 | (#162 fixture) | 84.90 | 73.83 | −11.07 | −13.0 % | 256 |
| 96 | edge dim | 85.04 | 73.78 | −11.26 | −13.2 % | 256 |
| 896 | Qwen2.5-0.5B | 155.74 | 129.82 | −25.92 | −16.6 % | 256 |
| 1024 | Qwen3-0.6B | 110.54 | 80.20 | −30.34 | −27.4 % | 256 |
| 1536 | Qwen2.5-1.5B | 155.60 | 120.82 | −34.78 | −22.4 % | 384 |
| 2048 | Qwen2.5-3B / Llama-3.2-1B | 118.75 | 96.21 | −22.54 | −19.0 % | 512 |
| 2560 | Qwen3-4B | 165.91 | 136.86 | −29.05 | −17.5 % | 640 |
| 3072 | Llama-3.2-3B | 160.84 | 113.20 | −47.64 | −29.6 % | 768 |
| 3584 | Qwen2.5-7B | 206.76 | 153.71 | −53.05 | −25.7 % | 896 |
| 4096 | Qwen3-8B | 182.23 | 132.83 | −49.40 | −27.1 % | 1024 |
| 5120 | Qwen2.5-14B | 232.32 | 159.18 | −73.14 | −31.5 % | 640 (2 passes) |

Design checks made before the crate edit: (a) the 8-lane block layout needs `d4 = d/4` to be a
multiple of 8. That holds for every `d % 32 == 0`, which `rms_norm_quant_pad40` and its callers
already require; (b) the width must be a multiple of 32 so every warp is wholly active and
`i & 7 == tid & 7` holds across passes; (c) a `__ballot_sync` mask keeps the cross-lane shuffles
inside the active lanes at partial widths (`d = 64` → 2 blocks, 16 of 256 lanes); a full-mask loop
violates this in the CUDA memory model even though GB10 did not trap it (mutation M4, §5);
(d) one pass up to `d4 = 1024`, balanced passes above it (5120 → 640 + 640), and a floor of 256 so
`d = 64/96` do not launch a single warp. A block-per-thread fused variant (each thread its own
32-element block, no shuffles) was also measured and rejected. It was slower than the 8-lane form
at every dim (`block-fused-256` at 1024: 102.36 vs 80.20 µs/token; at 5120: 265.69 vs 159.18),
because the block-per-thread write/quantize loop has low parallelism at small `nb` and loses to
the wider 8-lane mapping at every `d`.

## 3. Implementation

- **`src/cuda/kernels/ops_elementwise.cu`** — `rms_norm_quant_pad40` is one pass:
  - reduction unchanged in order and expression (lanes 0..31, stride-32 serial accumulation,
    `warp_reduce_sum`, `rsqrtf(ss/d + eps)` via `s_scale`);
  - per pass `base = 0, blockDim.x, ...`: `i = base + tid`, `act = i < d4`, `mask =
    __ballot_sync(0xFFFFFFFF, act)`; active lanes write `y4[i]` (the shipped `xv * scale * wv`
    expression), compute `amax` over their four values, `fmaxf` + `__shfl_xor_sync(mask, am, 4/2/1)`,
    `d = am/127`, `di = (d != 0) ? 1/d : 0`, write the f16 scale (g == 0), round/clamp/pack the four
    bytes at `out + 4 + 4*g`, sum the 4 ints and reduce with `__shfl_xor_sync(mask, ssum, 4/2/1)`;
    g == 0 writes the i32 sum at `out + 36`. No second barrier, no `y` re-read.
  - `__launch_bounds__(RNQ_MAX_THREADS = 1024)`.
- **Launcher** — `rms_norm_quant_pad40_block(d)`: `passes = ceil(d4 / 1024)`, `per = ceil(d4 /
  passes)`, `width = round_up_32(per)` clamped to `[256, 1024]`; one `<<<n, minfer_launch_block(...,
  block), 0, stream>>>` at `launch:rms_norm_quant_pad40` (unchanged site and kernel name, so the
  census and `tests/fixtures/cuda_launch_sites.tsv` stay at 201 sites).
- **`src/cuda/d35_probe_tests.rs`** — new `cuda_rms_norm_quant_pad40_fused_bitwise_across_hidden_dims`:
  for `d ∈ {64, 96, 896, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120}`, it compares path A
  (`rms_norm_f32` + the decode matmul's standalone `quantize_q8_0_pad40`, cache cleared) against
  path B (fused producer + MmqCache hit). It checks `y` bits, pad40 q8 bytes (used bytes; block
  padding `[2,4)` is unread by every consumer) and the following q8_0 MMVQ output bits. It then
  runs a 3-row pass through the raw launchers against `rms_norm_f32` + `quantize_q8_0_pad40`.
- **Fixture** — `scripts/bench_cells/1182-rnq-pad40-fuse-gb10.toml`: Qwen3-0.6B Q8_0 primary + four
  controls (0.5B Q8_0 hidden 896, 7B Q8_0 3584, Qwen3-8B Q8_0 4096, 14B Q4_K_M 5120), two greedy
  identities (baseline == candidate == `MINFER_NO_DECODE_A_FUSE=1`), and the node-trace decode nsys
  census (both binaries; launch counts pinned at 13,566 / 1,938).

## 4. Formal GB10 A/B, identity and nsys

Protocol: GB10 (CUDA 13.0), f16 KV, `n_ctx = 4096`, `tg128` from an empty KV context, 3 reps × 5
strict alternating rounds, medians. Baseline = master `1aabcfd6` (binary `c50c4477…`), candidate =
this branch (merged `9bb38d5f`, binary `8f3221f6…`), llama.cpp `ca3d5a3e1` (binary `ba18aeb9…`).
One exploratory window (`~/.cache/minfer/1182/bench-gb10/`) ran first while the host still held
~97 GB of page cache. The 0.6B and 0.5B cells had zero plane skips and gave 1.0150× / 1.0133×, but
the 7B/8B/14B controls loaded under the default optional-plane cap and skipped 251–607 planes per
arm (251–595 in the baseline arm; the raw-weight fallback, the same families on both arms). The
reported window was then taken after `echo 3 > /proc/sys/vm/drop_caches`
(`~/.cache/minfer/1182/bench-gb10-clean/`), where every cell admits its full plane set (0 skipped;
253/193/394/506/628 admitted).

| cell | baseline tok/s | candidate tok/s | candidate/baseline | per-round range | llama tok/s | candidate/llama | planes skipped | bar ≥0.995 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **Qwen3-0.6B Q8_0** (primary) | 294.16 | **298.05** | **1.0132×** (+1.32 %) | 1.0117–1.0163× | 291.68 | 1.0218× | 0 | **PASS** (≥1.005 bar) |
| Qwen2.5-0.5B Q8_0 | 336.16 | 340.05 | 1.0116× (+1.16 %) | 1.0077–1.0131× | 336.61 | 1.0102× | 0 | PASS |
| Qwen2.5-7B Q8_0 | 30.75 | 30.86 | 1.0036× (+0.36 %) | 0.9818–1.0085× | 31.10 | 0.9922× | 0 | PASS |
| Qwen3-8B Q8_0 | 28.80 | 28.80 | 1.0000× (0.00 %) | 0.9927–1.0191× | 28.95 | 0.9949× | 0 | PASS |
| Qwen2.5-14B Q4_K_M | 25.99 | 26.18 | 1.0073× (+0.73 %) | 0.9981–1.0104× | 24.17 | 1.0830× | 0 | PASS |

All six bar checks pass (the primary's two + one floor per control). The primary cell's rounds
separate (`min(candidate) > max(baseline)`; 297.68 vs 294.41). The controls' expected effect is
small at their measured token times: hidden 3584/4096 rms kernels save 53/49 µs/token on 32–35 ms
tokens = 0.15–0.17 %, and 14B Q4_K_M saves 124 µs/token on 38 ms = 0.32 %. Their ratios therefore
sit in measurement noise, and the directional result is positive in every cell. The 0.5B cell
(49 launches/token × 26 µs on a 2.9 ms token ≈ 0.7 % expected) gave +1.16 %, consistent with the
primary's larger-than-microbench share (graph-context per-launch time 2.62 µs > the replay
harness's 1.94–2.71 µs).

**Greedy identity** (`~/.cache/minfer/1182/bench-gb10/identity/`): Qwen3-0.6B Q8_0 (134 prompt
tokens, 20 generated) and Qwen2.5-0.5B Q8_0 (155 tokens, 20 generated) produce the same token
string on baseline, candidate and `MINFER_NO_DECODE_A_FUSE=1` (sha256 `04c38178…` and `581f1aff…`).

**nsys decode census** (`~/.cache/minfer/1182/bench-gb10/nsys/`, `--cuda-graph-trace=node`,
`bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`, 34 forwards; both binaries pinned):

| family | baseline inst / µs/token | candidate inst / µs/token | Δ |
|---|---:|---:|---:|
| `rms_norm_quant_pad40` | 1,938 / **154.60** | 1,938 / **106.85** | **−47.75 µs (−30.9 %)** |
| `q8_0_q8_mmvq` | 1,938 / 2,054.64 | 1,938 / 2,059.07 | +4.4 µs (noise) |
| `q8_0_p32_q8_mmvq` | 1,904 / 685.17 | 1,904 / 684.08 | −1.1 µs (noise) |
| total kernel time | 13,566 / **3,244.6** | 13,566 / **3,192.1** | **−52.5 µs (−1.62 %)** |

Launch counts are identical (`expect` PASS on both cases: 13,566 total, 1,938 rms, 1,904 p32, 952
`quantize_q8_0_pad40`). The rms family clears the pre-registered `< 130 µs/token` prediction. It
accounts for −47.8 of the −52.5 µs total; the remaining −4.7 µs is noise in the other families,
whose launch counts are identical.

## 5. Verification — tests, mutations, suites, A2000

- **New parity gate**: `cargo test --release --features cuda --lib
  cuda_rms_norm_quant_pad40_fused_bitwise_across_hidden_dims -- --test-threads=1` — **1 passed / 0
  failed** on GB10 and on the A2000 (11 dims + n = 3 rows); the existing
  `cuda_decode_a_quant_fuse_bitwise` (d = 5120) passes too.
- **Mutations** (`~/.cache/minfer/1182/logs/mutations.log`; one-line kernel edits, the new gate run,
  the good source restored after each):
  - **M1 lane slot** (`out + 4 + 4*g` → `out + 4 + 4*((g+1) & 7)`): **FAILED 0/1**, `d=64: fused
    pad40 q8 bytes differ from standalone`.
  - **M2 pass base** (`int b = i >> 3` → `int b = tid >> 3`): **FAILED 0/1**, `d=5120: fused pad40
    q8 bytes differ from standalone`. Only the two-pass hidden size catches it, so the gate's 5120
    row earns its place.
  - **M3 cross-lane amax** (`for (off = 4; off > 0; ...)` → `off > 4`, skipping the `fmaxf` shuffle):
    **FAILED 0/1**, `d=64: fused pad40 q8 bytes differ from standalone`.
  - **M4 full-warp mask** (`__ballot_sync(0xFFFFFFFFu, act)` → `0xFFFFFFFFu`): **PASSED 1/0**.
    The pre-registered expectation was a red gate (`d = 64` or `96`), and it is a **miss**: GB10
    executed the full-mask shuffles for the skipped lanes without trapping and the output bytes
    matched. The ballot mask stays as the CUDA-spec-correct form (every thread named in a
    `shfl.sync` mask must participate). The parity gate checks bytes, not the mask, so this guard
    is by-construction, not hardware-provable on this part.
  - **Width rule (pre-registered (c))**: not a parity mutation — the kernel is bitwise at any
    warp-multiple width (the old 128 width would still pass the gate). Its backing is the width
    sweep in §2 plus the ≥1.005 bar. The fused-128 variant measures ~107 µs/token at hidden 1024
    (V5, `microbench.cu`) vs 80.20 at 256, i.e. ~+0.3 % e2e, which would miss the bar.
  - **Restore**: good source rebuilt and the gate re-run green (1/0, rc=0).
- **GB10 CUDA suite**: `scripts/cuda_test.sh --no-fail-fast` — engine lib **736 / 0 / 23**, all
  targets **950 / 0 / 64** (CLI bin 168/0/35, integration 46/0/6 unchanged; +1 is the new test);
  the #162 launch audit stays at **201** sites and `tests/fixtures/cuda_launch_sites.tsv` matches.
- **GB10 real-model gates**: `FEATURES=cuda PARALLEL=0 scripts/real_model_gates.sh` — **35 / 0** on
  the default 0.5B config and **35 / 0** with
  `MINFER_BATCH_TEST_MODEL=~/.cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf`.
- **A2000 (nuc11btmi7, x86_64, CUDA 12.8.93, sm_86, A2000 UUID pinned)**:
  `scripts/cuda_test.sh --no-fail-fast` — engine lib **738 / 0 / 24**, all targets **952 / 0 / 65**
  (CLI bin 168/0/35, integration 46/0/6); the new parity test **1 / 0**; real-model gates **35 / 0**
  default and **35 / 0** Qwen3 override (logs on nuc11 under `~/.cache/minfer/1182/logs/`).
- **CPU**: no CPU source changed and the new test is `cuda`-gated, so the CPU unit rows are
  unchanged (GB10 743/0/49, x86_64 745 by CI derivation, macOS 780 derived).
- **Formatting / docs**: `rustfmt` 1.97.1 clean; `check_anchor_drift.py origin/master` 0 stale,
  `check_doc_pins.py` 16/16, links (2,672), hashes (+ selftest), line anchors (0 misses), counts,
  includes, copies, citations, status, baselines, support matrix, env vars, ADR, dead-code, source
  layout, `build_book` + book links/coverage (395 pages), `check_figures --strict` (52 figures, 0
  errors), `git diff --check` — green; plus `scripts/classify_changes.py --selftest`.

## 6. README refresh, ledger and scope

- **README Performance rows**: the four rows the window covers are refreshed from the clean window:
  Qwen3-0.6B Q8_0 decode 296.8 → **298.1 tok/s** (0.990× → **1.022×** llama 291.7), Qwen2.5-7B Q8_0
  30.5 → **30.9** (0.975× → **0.992×** llama 31.1), Qwen3-8B Q8_0 28.9 → **28.8** (0.981× → **0.995×**
  llama 28.9), Qwen2.5-14B Q4_K_M 26.1 → **26.2** (1.063× → **1.083×** llama 24.2). The candidate
  absolute tok/s moved only −0.3…+1.3 %; the ratio moves are dominated by same-window llama drift
  (the 0.6B row's llama measured 291.7 here vs 299.8 in record 218). The README states that
  explicitly ("same window per row"). Prefill columns and the other eight rows are untouched.
  `docs/assets/readme-performance.svg` was regenerated for the four rows (axis mapping
  `x = 681.1 + (ratio − 0.80) × 531`, colours flipped for the 0.6B row), aria-label + source footer
  (`records 216/218/219/226/228/232`) updated, and the page rendered in headless Chromium
  (`~/.cache/ms-playwright/chromium_headless_shell-1234`) at 1120 CSS px, 2× DPR in light and dark
  modes (`~/.cache/minfer/1182/svg/{light,dark}.png`): all 12 rows, labels and the parity line
  read cleanly, no overlap. `check_figures.py --root . --strict` passes.
- **README prose**: the window list is now six windows; the record-232 window is attributed to the
  four decode cells; the decode narrative lists Qwen3-0.6B Q8_0 as ahead (1.022×) and 8B/7B Q8_0
  as behind (0.995×/0.992×); the figure alt-text range is 0.99–1.14×; the tolerance note adds
  #1182 to the bitwise-by-construction list; the decode-path paragraph gains the one-pass
  `rms_norm_quant_pad40` sentence.
- **Tolerance class**: none added — the change is bitwise (parity gate §5); no f32/q8/MMVQ output
  changed, and no `MINFER_*` knob, env var, launch site, plane, support-matrix row or ADR changed.
- **Scope**: `src/cuda/kernels/ops_elementwise.cu` (kernel + launcher), one new CUDA test, one new
  bench fixture, docs (record, README+SVG, SUMMARY/index, TEST-BASELINES+toml, tutorial/walkthrough
  anchors and pin, CUDA_OPTIMIZATION, CUDA-DECODE-CAMPAIGN). `swiglu_quant_pad40` was not touched
  (it has a per-gate-row epilogue, not this one). No change to the warp-0 reduction order, the
  `MmqCache`, or any caller.

## 7. Follow-ups and lessons

- **Follow-ups**: (a) the remaining Qwen3 Q8_0 gap is tracked on #1135/#1142; the #1182 census
  leaves `gqa_attn_split_*` + `attn_norm_rope_store_f32` + `quantize_q8_0_pad40` as the next
  non-weight families. (b) The A2000/Turing side is only suite + gate verified here (no A2000
  decode benchmark; the kernel is geometry-clean at 256 threads, and the 128-thread shipped form
  was also A2000-tested). (c) The other eight README rows are not re-measured here: they are
  bitwise-unaffected by #1182. Their decode cells predate it, so a full 24-cell README window
  (with `Weights+planes` memory cells) stays a separate README-campaign task.
- **Lessons**:
  1. **The epilogue's per-thread block ownership was the cost, not the reduction.** The warp-0
     sum order is pinned by parity, and the reduction phase is ~0.54 µs/launch at hidden 1024;
     the two-phase epilogue's block-per-thread mapping was what left 96 of 128 threads idle and
     forced a y round-trip. Eight-lane block ownership removes both without touching the sum.
  2. **Size the block to the row.** The winner is not a fixed width: one pass up to 4096 and two
     balanced passes at 5120 beat a fixed 128/256/512 at every dim, and the microbench's width
     sweep is what found the 640/768/896/1024 steps (e.g. hidden 3584: 168–204 µs/token at
     ≤512 vs 153.7 at 896).
  3. **Bitwise is a construction, not a hope.** Exact max (order-free), exact int sum (associative),
     element-local `rintf`/clamp and untouched f32 expressions make the parity gate a proof of
     the lane map rather than a tolerance check. The `__ballot_sync` mask keeps the spec-UB path
     closed even where hardware happens not to trap it.
  4. **A non-clean window is not a benchmark window.** The first run's controls skipped planes
     under page-cache pressure. Dropping the page cache and re-running produced the zero-skip
     window this record reports. The exploratory window is kept as context (both arms always
     loaded identically, so its ratios were still valid, just not production-representative).

← [231 · #1115: MXFP4/NVFP4 GGUF type sizes match llama.cpp's block layout](./231-mxfp4-nvfp4-type-sizes.md) ·
[Index](./index.md) · [#1182](https://github.com/yusiwen/minfer/issues/1182)
