# 221 · #851 — hd-64 f16/f32 decode attention: four KV cells per warp + shared split-combine weights (LANDED)

> **Result**: Qwen2.5-0.5B's hd-64 f16 decode attention falls **21.06–21.18 → 14.37–14.40 µs/layer**
> (partial 18.30 → 12.16, combine 2.78 → 2.21; the issue's ≤ 14.6 µs/layer bar is met). At KV
> depth 2048 the Qwen2.5-0.5B Q4_K_M decode step rises **349.9 → 371.1 tok/s = 1.0606× baseline**
> and **0.9609× llama-bench** (386.2; baseline was 0.9059×). The README empty-KV row is flat
> (411.7 → 413.9 tok/s = 1.0053×), f32 KV improves **342.4 → 369.9 (1.0805×)** and the packed q8_0
> arm's combine gets faster while its partial is untouched (15.84 → 15.04–15.20 µs/layer; step
> 363.0 → 364.5 = 1.0040×). The formal window passed **12/12 bars** (`--strict-bars` exit 0) and both
> unchanged-model identities; the change is a **tolerance class** (40-step max |Δlogit| 0.4898 vs
> the baseline f16 body, argmax 40/40, greedy identical; candidate f16 vs f32 greedy identical),
> while `cuda_map_window_matches_the_span_over_the_same_rows` and
> `cuda_verify_attention_nt_invariance` stay **bitwise**.
> **Bar** (pre-registered on [#851](https://github.com/yusiwen/minfer/issues/851), 2026-12-28, in a
> comment posted before the formal window; fixture `scripts/bench_cells/851-gb10.toml` at `cbb219f`,
> amended at `0447bc5` for a 7B identity token-count typo only): f16 attention partial+combine
> median ≤ **14.6 µs/layer**; 0.5B Q4_K_M `bench -p 2048 -n 128 -r 3 --n-ctx 4096`
> candidate/baseline ≥ **1.02** and candidate/llama at depth 2048 ≥ **0.93**; controls ≥ 0.99;
> tolerance class. Verdict: **MET** — kernel **14.37–14.40 µs/layer**, step **1.0606× baseline /
> 0.9609× llama**, every control ≥ 0.99, identities identical.
> **Commit**: code `d7a9f35`; fixture `cbb219f` + amendment `0447bc5`. **Date**: 2026-12-28.
> **Box**: `dgxspark` (aarch64, GB10 sm_121, 48 SMs, driver 580.196.07, CUDA 13.0, Rust 1.100.1);
> baseline binary `368a392e…` (master `bbba6e3`), candidate `e9421e49…`.

## 1. Background — where things stood

Qwen2.5-0.5B-Instruct has 24 layers, hidden 896, 14 query heads, 2 KV heads and **head dim 64**
(hd 64). Its decode attention is the split-KV path: `gqa_attn_split_partial` launches
`dim3(ATTN_SPLITS=32, n_head=14)` = 448 one-warp blocks, each warp owning one `(split, head)` and
walking four cells at a time, followed by `gqa_attn_split_combine` (64 threads per head: one per
output dim).

Record 112 (#847) took the **packed Q8_0** hd-64 body from two cells per warp to four cells per warp
(four 8-lane groups, 8 dims per lane, 3-step reduction) and measured the partial kernel 20.65 →
13.34 µs/layer. The f16 and f32 element layouts were explicitly left on the older one-warp body:
`d0 = lane_id * 4`, so only lanes 0–15 are live at hd 64, a 5-step warp reduction (`off 16,8,4,2,1`),
and a combine kernel that recomputes each split's `expf` weight in all 64 output threads. Issue #851
named the same lever for the element layouts and set the bar used here.

Today's baseline at the record-110/112 protocol (`bench -p 2048 -n 128 -r 3 --n-ctx 4096`,
0.5B q4_0, f16 KV) measured **partial 18.30–18.40 µs/layer, combine 2.75–2.78, total 21.06–21.18**
(post-formal captures; first calibration 18.27 + 2.75 = 21.06). The f32 KV arm measured
19.74–19.78 + 2.72–2.75 = 22.46–22.53; the packed q8_0 arm 13.06 + 2.78 = 15.84. The decode step at
KV depth 2048 was **349.9 tok/s** while llama-bench (`-n 128 -d 2048`) ran **386.2** — a 0.906×
ratio; at empty KV (the README row) minfer measured 411.7 vs llama 407.3 (1.011×). The attention
partial is therefore a ~0.5 ms/token stream at depth 2048 and only ~0.05 ms/token at empty KV —
the reason the long-context step is the lever's protocol.

## 2. Principle — the GPU mechanism

At hd 64 the one-warp body leaves half the warp idle (16 of 32 lanes). The split grid is fixed at
448 warps over 48 SMs (≈9.3 warps/SM, ~19 % of the warp slots), so the kernel is latency-bound on the
per-cell serial chain, not bandwidth-bound. Two levers act on that chain:

1. **Four KV cells in flight per warp** — the warp's 32 lanes split into four 8-lane groups; each
   group owns a quarter of the split's cells and each lane owns 8 dims (two `float4`s). The K dot is
   two `float4` products per lane (f16: one 16-byte load of eight halves, converted through four
   `__half2`; f32: two `float4` loads), reduced over 8 lanes with 3 shuffles instead of 5, and the
   four groups' `(mx, S, oc)` merge pairwise (offset 8, then 16) with the split-combine formula. The
   per-cell serial chain now runs for `quart = ceil(chunk/4)` iterations instead of `chunk`, at the
   same warp count.
2. **Per-head split weights** — the combine kernel's 32 split `expf(mx_sp - gmx)` values are the same
   for every output dim; computing them once per head in shared memory (and `S` once, with the same
   ascending-split order) removes 64× the expf work and the repeated `mx` loads. The output stays
   **bitwise-identical** to the old combine because the max is exact, each split's `expf` input is
   unchanged, and the `S`/`acc` sums keep their ascending order.

Both levers preserve the per-row arithmetic; only the association of the float sums changes, which is
why the result is a tolerance class (as #851 anticipated) rather than a byte claim.

## 3. Implementation

### 3.1 Design choices (why this shape and not another)

- **Element 4-cell body only at `hd == 64`**, behind `if constexpr (!Q8DP4A && LAYOUT != KV_LAYOUT_Q8_0)`:
  f16/f32 get the new body; the packed Q8_0 arm (dp4a or convert) keeps its own path and hd 128 keeps
  the 1-warp / 4-warp hybrid bodies untouched. The verify batch (`gqa_attn_split_partial_bt`) adopts
  the same body so `cuda_verify_attention_nt_invariance` stays bitwise at hd 64.
- **F16 loads eight halves at once**: a row is `nk·hd·2` bytes (a multiple of 128 at hd 64) and each
  8-dim lane boundary is `d0·2 = li·16`, so `kv8_elem<F16>` reads one aligned 16-byte `uint4` and
  converts four `__half2` pairs; f32 reads two `float4`s. The 16-lane body's `kv4` loaded two `half2`
  per four dims — four loads per eight dims.
- **Shared-weight combine, not a new combine layout**: the partial layout and launch shape stay; only
  the per-thread `expf`/`mx` work moves to shared memory. `gqa_attn_split_combine_bt` keeps the old
  form and remains bitwise-equal to the new sequential combine by the same arithmetic order.
- **No new kernel, launch site, op, plane, default or env**: the two existing kernels change bodies;
  launch sites stay 190.

### 3.2 Key code

The four-group partial (excerpt; `src/cuda/kernels/attention_decode.cu`):

```cuda
const int g = lane_id >> 3, li = lane_id & 7, d0 = li * 8;
const int quart = (chunk + 3) / 4;
const int lo_g = lo + g * quart, hi_g = min(hi, lo_g + quart);
...
for (int base_l = 0; base_l < quart; base_l += 4) {
    // 4 cells staged per group; kv8_elem loads two float4s (f32) or one uint4 (f16)
    kv8_elem<LAYOUT>(kv_row(k, cell[j], row_bytes), hk * hd + d0, ka[j], kb[j]);
    kv8_elem<LAYOUT>(kv_row(v, cell[j], row_bytes), hk * hd + d0, va[j], vb[j]);
    ...
    float d = qa.x*ka[j].x + ... + qb.w*kb[j].w;
    for (int off = 4; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFF, d, off, 8);
    // masked online softmax (invalid rows: s = -INFINITY, corr = 1, e = 0)
}
// pairwise merge of the four groups (offset 8, then 16)
```

The combine kernel precomputes `s_mx[32]`, `s_gmx`, `s_w[32] = expf(s_mx - s_gmx)` and `s_S` once per
head, then keeps the sequential ascending loops for `S` and `acc`:

```cuda
for (int sp = i; sp < ATTN_SPLITS; sp += nb) s_mx[sp] = partial[((size_t)sp*nh + h)*pstr];
...
for (int sp = i; sp < ATTN_SPLITS; sp += nb) s_w[sp] = expf(s_mx[sp] - gmx);
...
for (int sp = 0; sp < ATTN_SPLITS; sp++) acc += partial[((size_t)sp*nh + h)*pstr + 4 + i] * s_w[sp];
```

### 3.3 Pitfalls

- **The combine output was bitwise before and had to stay so.** `gqa_attn_split_combine_bt` was not
  touched; the sequential combine's new shared-weight form keeps the exact `expf` inputs and the
  ascending `S`/`acc` sums, so the verify-invariance gate still compares bitwise across the two
  combine kernels. A different `S` reduction order (e.g. a warp sum) would have broken it.
- **F16 alignment was the load lever.** The element 4-cell body without `kv8_elem` measured partial
  12.35 µs/layer; with the 16-byte half8 loads it measured 12.03. F32's two `float4`s already had
  that width, and f32 partial came out slightly faster than f16 (11.78 vs 12.03).
- **The combine cost was not noise.** Candidate combine measured 2.78–2.85 µs/layer against the
  baseline 2.72–2.75 with the partial work changed, pushing the total to 14.82–14.85 — above the
  14.6 bar. Recomputing the weights per head brought combine to 2.21 (f16) / 2.18 (f32) / 2.08 (q8_0).
- **Decode-at-depth was not expressible in the harness.** `bench_matrix.py`'s decode cells always ran
  `-p 0`; the lever lives at KV depth. The harness gained optional `pp` on decode cells (minfer
  `-p pp -n n`, llama-bench `-p 0 -n n -d pp`) with five selftest checks; `pp = 0` is unchanged.
- **The 7B identity expected-token count was wrong in the first fixture commit.** The 7B tokenizer maps
  `identity-134.txt` to 155 tokens (the 1110 fixture records 155); the first window's identity arms
  were already byte-identical, only the count assertion failed. Amendment `0447bc5` fixed the count
  and the identity cases were re-run with `--resume` (cells skipped); no cell, arm or bar changed.

## 4. Verification

- **New/extended gates (GB10 and RTX A2000):** `cuda_attn_split_decode_parity` now includes an
  hd-64 shape (nh 4, nk 2, pos0 sweep across split/group boundaries) against the CPU reference for
  f32 and f16 (passed 1/0 both boxes); `cuda_verify_attention_nt_invariance` now includes the 0.5B
  dims (14:2, hd 64) and stays bitwise across batched vs sequential decode (1/0 both);
  `cuda_map_window_matches_the_span_over_the_same_rows` (104 cases, all layouts/head dims) stays
  bitwise (1/0 both); `cuda_windowed_attention_matches_causal_for_long_windows` 1/0.
- **Full CUDA suite:** GB10 `scripts/cuda_test.sh --no-fail-fast` **937 / 0 / 64** all targets (lib
  **723 / 0 / 23**); A2000 **939 / 0 / 65** (lib **725 / 0 / 24**). No test count changed (two
  existing tests gained shapes).
- **Real-model gates:** `FEATURES=cuda scripts/real_model_gates.sh` **35 / 0** on both 0.5B and
  Qwen3-0.6B Q8_0 configurations, on both boxes.
- **compute-sanitizer memcheck:** hd-64 parity and verify-invariance, **0 errors** on both boxes.
- **issue162:** `MINFER_TEST_ISSUE162=1 scripts/cuda_test.sh issue162` **5 / 0** both boxes; launch
  sites **190 / 190** unchanged (`check_cuda_launch_returns.py --check-fixture` exit 0).
- **`bench_matrix.py --selftest`:** 71 pass / 0 fail (5 new checks for decode-at-depth).
- **Tolerance calibration** (formal binaries, Qwen2.5-0.5B Q4_K_M, `identity-134` prompt, 40 greedy
  decode steps, f16 KV): baseline f16 vs candidate f16 — max |Δlogit| **0.4898**, argmax **40/40**,
  greedy text identical; candidate f16 vs candidate f32 — 0.5794, 40/40, identical; baseline f16 vs
  candidate f32 — 0.5746, 40/40, identical; candidate f16 vs candidate q8_0 KV — 31.44, 11/40,
  greedy differs (the packed KV format's own quantization noise; its kernel is unchanged).
- **A2000 smoke (nuc11, CUDA 12.8, A2000 pinned):** 0.5B Q4_K_M `-p 2048 -n 128` **255.78 → 287.89
  tok/s = 1.1255×**; empty KV 331.39 → 330.63 = 0.9977× (cross-GPU smoke, not a bar verdict).
- **Full evidence:** window `/tmp/bench-851` (`summary.md`/`summary.json`, 102 rounds + identities),
  nsys captures `/tmp/851/nsys/win4-*`, tolerance dumps `/tmp/851/dump/`, A2000 logs on nuc11 under
  `/tmp/851-nuc11-*`, A2000 binaries `/tmp/851/bin/minfer-{base,cand}`.

## 5. Results

### 5.1 Kernel medians (GB10, 0.5B q4_0, `bench -p 2048 -n 128 -r 3 --n-ctx 4096`, nsys medians of 15,360–24,576 instances, two captures per arm)

| arm | partial (µs/layer) | combine (µs/layer) | total (µs/layer) | total ratio |
|---|---:|---:|---:|---:|
| f16 baseline | 18.30–18.40 | 2.75–2.78 | 21.06–21.18 | 1.00× |
| **f16 candidate** | **12.16–12.19** | **2.21** | **14.37–14.40** | **1.46–1.47×** |
| f32 baseline | 19.74–19.78 | 2.72–2.75 | 22.46–22.53 | 1.00× |
| f32 candidate | 11.78 | 2.18 | 13.95 | 1.61× |
| q8_0 baseline | 13.06 | 2.78 | 15.84 | 1.00× |
| q8_0 candidate | 12.96–13.12 | 2.08 | 15.04–15.20 | 1.04–1.05× |

The issue bar (f16 partial+combine ≤ 14.6 µs/layer) is met at **14.37–14.40**.

### 5.2 Formal GB10 A/B window (`scripts/bench_cells/851-gb10.toml`, `/tmp/bench-851`, 5 rounds × 3 reps unless noted; medians)

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| **0.5B Q4_K_M p2048** | 349.9 | **371.1 tok/s** | 386.2 | **1.0606×** | **0.9609×** | ≥1.02 / ≥0.93 — **PASS** |
| 0.5B Q4_K_M tg128 (empty KV) | 411.7 | 413.9 | 407.3 | 1.0053× | 1.0161× | ≥0.99 / ≥0.99 — PASS |
| 0.5B Q4_0 p2048 | 346.0 | 366.3 | — | 1.0588× | — | ≥0.99 — PASS |
| 0.5B Q4_K_M p2048, f32 KV | 342.4 | 369.9 | — | 1.0805× | — | ≥0.99 — PASS |
| 0.5B Q4_K_M p2048, q8_0 KV | 363.0 | 364.5 | — | 1.0040× | — | ≥0.99 — PASS |
| 0.5B Q4_K_M pp2048 | 31,300.9 | 31,336.6 | — | 1.0011× | — | ≥0.99 — PASS |
| Qwen3-0.6B Q4_K_M tg128 | 384.4 | 386.4 | — | 1.0050× | — | ≥0.99 — PASS |
| Qwen3-0.6B Q8_0 tg128 | 295.3 | 296.5 | — | 1.0040× | — | ≥0.99 — PASS |
| 7B Q4_K_M tg128 | 54.5 | 54.4 | — | 0.9993× | — | ≥0.99 — PASS |
| 14B Q4_K_M tg128 | 26.1 | 26.0 | — | 0.9973× | — | ≥0.99 — PASS |

**12/12 bars pass**, `--strict-bars` exit 0, 0 errors, `identity`: Qwen3-0.6B Q4_K_M 20 greedy
tokens identical (`d3636ae6…`, 134 prompt tokens) and Qwen2.5-7B Q4_K_M identical
(`03791cfc…`, 155 prompt tokens). Baseline/llama at depth 2048 is 0.9059×; candidate/llama 0.9609×.

## 6. Lessons

1. **At a fixed small grid, the per-warp serial chain is the lever.** Four cells per warp (8 lanes × 8
   dims) cut the f16 hd-64 partial by 1.50× with the same 448 warps; the packed arm had already
   demonstrated the shape in record 112.
2. **Load width follows alignment, not effort.** F16's eight halves are 16-byte aligned at every 8-dim
   lane boundary, so one `uint4` replaced four `half2` loads; that was worth ~0.32 µs/layer of partial.
3. **A "no-op" kernel can be the bar-breaker.** The combine kernel was not part of the lever, but its
   per-thread expf recomputation (2.78 µs/layer) kept the total above 14.6; computing the 32 weights
   once per head in shared memory took it to 2.21 µs/layer while staying bitwise.
4. **Measure the lever where it acts.** At empty KV the f16 partial is 2.02 µs/layer (1.9 % of the
   step), so the README row is a control, not the target; the depth-2048 step is where the 24-layer
   attention stream lives. The harness's decode cells now express that (`pp > 0`).
