# 233 · #1185 — decode attention output: the pad40 quantize fuses into `gqa_attn_split_combine`

> **Result**: the nt = 1 decode attention combine wrote only the f32 `o` row, so the following
> `attn_output` (o_proj) MatMul missed the `MmqCache` and launched a standalone
> `quantize_q8_0_pad40` per layer — **28 launches/token on Qwen3-0.6B Q8_0** (24/28/36/48 for
> Qwen2.5-0.5B / Qwen3-0.6B,4B,8B / Qwen2.5-7B,14B; the remaining fixed work records 217/218
> named). `gqa_attn_split_combine` now also writes the pad40 plane when handed a non-null `q8`
> pointer: `blockDim == hd` and the eligibility gate `hd % 32 == 0` make every active warp exactly
> one 32-element Q8_0 block (`b = h * (hd/32) + warp`); five `fmaxf` `__shfl_xor_sync` steps give
> the exact block `amax` (lane 0 writes the f16 scale at `dst+0`), element-local `rintf`/clamp
> reproduces the standalone kernel's payload byte at `dst[4+lane]`, and five integer `shfl_xor`
> steps give the exact sum (lane 0 writes it at `dst+36`). The expression set is the standalone
> kernel's, so **`o` f32 bits, the pad40 used bytes and the following q8_0 MMVQ output bits are
> bit-identical** (new parity gate across 7 (nh, hd, KV-layout) cases, including hd 64 and packed
> q8_0 KV) and the 0.6B Q8_0 / 0.5B Q4_K_M greedy identities are byte-identical across baseline,
> candidate and `MINFER_NO_DECODE_A_FUSE=1`. Microbenchmark (captured graph replay, exact shipped
> bodies): combine + standalone quantize vs fused combine per token — Qwen3-0.6B **92.22 → 67.18
> µs** (−27.2 %), Qwen2.5-0.5B **76.50 → 55.28** (−27.7 %), Qwen2.5-7B **99.52 → 65.58** (−34.1 %),
> Qwen3-8B **132.23 → 85.97** (−35.0 %), Qwen2.5-14B **180.87 → 114.65** (−36.6 %), all `o`/q8
> bitwise equal. Formal clean-window GB10 A/B (5 alternating rounds × 3 reps, f16 KV, `n_ctx 4096`, zero optional-plane skips): primary Qwen3-0.6B Q8_0 `tg128`
> **298.51 → 301.40 tok/s = 1.0097× baseline** (bar ≥ 1.005 **PASS**, per-round 1.0085–1.0131×,
> **1.0285× llama** in the same window); 0.5B Q4_K_M **1.0089×**, 0.6B Q4_K_M **1.0126×**, 7B
> Q4_K_M **1.0024×**, 8B Q8_0 **1.0045×**, 14B Q4_K_M **1.0008×** (bar ≥ 0.995 PASS); the 7B Q8_0
> control **missed its ≥ 0.995 bar in the main window (0.9859×, baseline arm outlier)** and passed
> its fresh clean-window recheck (**30.80 → 30.96 = 1.0052×**). nsys decode census keeps the
> combine count at 952 while `quantize_q8_0_pad40` drops **952 → 0** and total launches **13,566 →
> 12,614**: combine + quantize falls **98.44 → 69.20 µs/token** (−29.7 %, matching the e2e token
> time). No new launch site (201), no new `MINFER_*` knob, no ADR. Seven README decode rows and the
> SVG are refreshed. **Commit**: PR [#1187](https://github.com/yusiwen/minfer/pull/1187) merged as `9aefb6e9`
> (rebase): code + tests `5e64e16c`, fixture `52cfa938`, docs `f2b324da` + anchor fix `9aefb6e9`.
> **ADR**: none — a kernel epilogue and a decode-only producer window; no format, op, vocabulary or
> default change (the `MmqCache` and its `MINFER_NO_DECODE_A_FUSE` opt-out already existed from
> D3-5 1a). **Date**: 2026-12-29. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) for the
> microbench, A/B, nsys and suites; `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8.93) for
> the A2000 suite. **llama.cpp**: `ca3d5a3e1`. **Issue**:
> [#1185](https://github.com/yusiwen/minfer/issues/1185).

## 1. Background — the attention-output quantize in the Qwen3-0.6B Q8_0 decode census

The #1182 clean-window census (`~/.cache/minfer/1182/bench-gb10/nsys/`, 34 forwards,
`nsys --cuda-graph-trace=node`) puts Qwen3-0.6B Q8_0 decode at **13,566 launches / 3.192 ms kernel
time per token**. Weight kernels are 86 %. The two largest non-weight families are the decode
attention combine and the attention-output quantize:

| kernel family | launches/token | µs/token | µs/launch |
|---|---:|---:|---:|
| `gqa_attn_split_combine` | 28 | 61.04–61.72 | 2.18–2.20 |
| `quantize_q8_0_pad40` | 28 | 36.35–37.77 | 1.30–1.35 |

The 28 `quantize_q8_0_pad40` launches are the `attn_output` MatMul's activation quantize: the
decode combine writes `o[h*hd + i]` but records no `MmqCache` plane, so the MatMul misses and
quantizes the attention-output row itself. The prefill analog already landed in #1081/#1084 (the
pad40_t prepass inside the causal FA prefill epilogue, records 198/199). Decode had no epilogue.

The geometry is set by the layer count and `n_head*hd` width: Qwen2.5-0.5B has 24 layers at 896
(14 heads × hd 64), Qwen3-0.6B 28 at 2048 (16×128), Qwen2.5-7B 28 at 3584 (28×128), Qwen3-4B and
Qwen3-8B 36 at 4096 (32×128), and Qwen2.5-14B 48 at 5120 (40×128). The `attn_output` weight types
in the measured set are Q8_0 (Qwen3-0.6B Q8_0, Qwen2.5-7B Q8_0, Qwen3-8B Q8_0), Q4_K
(Qwen3-0.6B/4B/8B Q4_K_M, Qwen2.5-7B/14B Q4_K_M) and Q5_0 (Qwen2.5-0.5B Q4_K_M). Every one of
them takes a pad40 decode-MMVQ arm, so every one is inside the producer window.

## 2. Microbenchmark — captured graph replay, every variant bitwise

Harness: `~/.cache/minfer/attnq/microbench.cu` (standalone, CUDA 13.0, sm_121 on GB10). It carries
the shipped `gqa_attn_split_combine` body, the standalone `quantize_q8_0_pad40` body and the
fused variant. It replays a captured graph of one layer's launches (`layers` × combine(+quantize)
vs `layers` × fused combine) 200 times, and compares the `o` bits and pad40 used bytes with
`memcmp` against the unfused arm.

| model shape | `nh` | `hd` | layers | combine + quantize µs/token | fused µs/token | Δ | `o` / q8 |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B (dim 2048) | 16 | 128 | 28 | 92.22 | **67.18** | **−25.04 µs (−27.2 %)** | ok / ok |
| Qwen2.5-0.5B (dim 896) | 14 | 64 | 24 | 76.50 | **55.28** | **−21.22 µs (−27.7 %)** | ok / ok |
| Qwen2.5-7B (dim 3584) | 28 | 128 | 28 | 99.52 | **65.58** | **−33.94 µs (−34.1 %)** | ok / ok |
| Qwen3-8B (dim 4096) | 32 | 128 | 36 | 132.23 | **85.97** | **−46.26 µs (−35.0 %)** | ok / ok |
| Qwen2.5-14B (dim 5120) | 40 | 128 | 48 | 180.87 | **114.65** | **−66.22 µs (−36.6 %)** | ok / ok |

The fused combine costs ~0.4 µs/layer over combine alone (0.6B: 2.40 vs 2.01 µs/layer) and removes
the 1.35 µs/layer standalone quantize launch. Expected e2e: ~−25 µs/token on the 3.36 ms
Qwen3-0.6B Q8_0 token ≈ **+0.75 %**; 0.5B ≈ +0.7 %; 7B/8B/14B ≈ +0.1–0.2 % (their token time
scales with weight bytes).

Design checks made before the crate edit: (a) the warp-is-a-block mapping needs `hd % 32 == 0`
(and `blockDim == hd`, which the combine already launches), so the eligibility map rejects
`hd = 48`; (b) the combine's thread `i` is exactly the element index `i < hd`, and for `hd` a
whole number of warps every `shfl_xor_sync(0xFFFFFFFFu, …)` names only participating lanes; (c) the
five-step tree gives the exact `fmaxf` of 32 values (order-free) and the exact integer sum
(associative), so the plane is bitwise by construction rather than by tolerance; (d) the `o` write
and the whole split/combine reduction stay verbatim, and `q8 == nullptr` is the previous launch.

## 3. Implementation

- **`src/cuda/kernels/attention_decode.cu`** — `gqa_attn_split_combine` gains a `uint8_t* q8`
  parameter (after `o`). After `o[h*hd + i] = out;` it returns when `q8 == nullptr`; otherwise
  `warp = i >> 5`, `lane = i & 31`, `b = h * (hd >> 5) + warp`, `dst = q8 + b * Q8PB`, then the
  exact `am` tree (`fmaxf` + `__shfl_xor_sync`), `d = am / 127.0f`, `di = (d != 0) ? 1/d : 0`,
  `q = int(rintf(out * di))` clamped to [−128, 127], lane 0 writes the f16 scale at `dst+0` and
  the i32 sum at `dst+36`, and each lane writes payload byte `dst[4 + lane]`. The three split
  launchers (`launch_gqa_attn_split_{f16kv,f32kv,q8_0}`) take the optional `q8` pointer and pass
  it through; launch sites, names and counts are unchanged (201 sites).
- **`src/cuda/methods/attention.rs`** — the three `extern "C"` declarations gain `q8`;
  `gqa_attn_split` delegates to a new private `gqa_attn_split_inner(..., null_mut())`; the new
  `gqa_attn_split_quant` grows `buf_q8_decode` to `(dim/32)*40` bytes, runs the same inner dispatch
  with the pointer and calls `record_mmq_cache_native(o as usize, 1, dim, q8 as usize)`.
  `decode_mmvq_pad40_ready(ttype, od, id)` mirrors the nt == 1 arms of `matmul_f32_ptr_layout`
  (Q8_0 `id ≥ 256`; Q4_K tier floor; Q5_K/Q6_K `od*id ≥ 100 000`; Q4_0 `id ≥ 2048`; Q5_0
  `id ≥ 256`; each with its dispatch opt-out) plus `id % 32 == 0`.
- **`src/graph/cuda_backend.rs`** — `CudaBackend::decode_attn_pad40` (a `HashSet<usize>` filled by
  `set_fused_a_map`): every direct, immediately following consumer of the Attn node is a CUDA
  non-transposed `MatMul` with `in_dim == n_head*hd` whose weight type/geometry passes
  `decode_mmvq_pad40_ready`, `hd` is in [32, 1024] and a whole number of warps, and the Attn node
  is not a graph output. `execute_node_inner`'s nt == 1 arm calls `gqa_attn_split_quant` when the
  map allows and `MINFER_NO_DECODE_A_FUSE` is clear, else `gqa_attn_split`. The `MmqCache` is
  cleared at the Attn node's start and preserved by the immediately following `MatMul`, so the
  recorded entry is the one the MatMul hits; `nt != 1`, the batched verify path and prefill are
  untouched.
- **`src/cuda/d35_probe_tests.rs`** — new `cuda_decode_attn_output_pad40_fused_bitwise`: unfused
  (`gqa_attn_split` + `q8_0_decode_mmvq` with a cleared cache → standalone `quantize_q8_0_pad40`)
  vs fused (`gqa_attn_split_quant` + the cache-hitting `q8_0_decode_mmvq`) at (nh, hd) = (16,128),
  (14,64), (28,128), (32,128), (40,128) on f16 KV and (16,128) on f32 and packed q8_0 KV,
  comparing `o` bits, the whole pad40 bytes and the q8_0 MMVQ output bits.
- **`src/graph/cuda_backend/tests/pad40_attn.rs`** — new
  `decode_attn_output_pad40_map_requires_strict_consumer_window`: Q8_0/Q4_K/Q5_0/Q5_K/Q6_K/Q4_0
  consumers admitted; F32/F16 weight, CPU consumer, interleaved node, producer output, in_dim
  mismatch, `hd = 48` (not whole warps), Q5_K `od*id` below the floor and Q4_0 `id` below the floor
  rejected; the Q8_0/Q5_K/Q6_K/Q5_0/Q4_0 opt-outs close the map (Q4_K has no dispatch opt-out).
- **`src/cuda/issue162_tests/sites.rs`** — the five direct split-launcher fixture calls pass
  `null_mut()` for the new pointer (site inventory unchanged).
- **Fixture** — `scripts/bench_cells/1185-attn-q8-gb10.toml`: Qwen3-0.6B Q8_0 primary + controls
  (0.5B Q4_K_M, 0.6B Q4_K_M, 7B Q4_K_M, 7B Q8_0, 8B Q8_0, 14B Q4_K_M), two greedy identities
  (baseline == candidate == `MINFER_NO_DECODE_A_FUSE=1`), and the node-trace decode nsys census
  (both binaries; combine 952, `quantize_q8_0_pad40` 952 → 0, rms 1,938, total 13,566 → 12,614).

## 4. Formal GB10 A/B, identity and nsys

Protocol: GB10 (CUDA 13.0), f16 KV, `n_ctx = 4096`, `tg128` from an empty KV context, 3 reps × 5
strict alternating rounds, medians. Baseline = master `b8598752` (binary `8f3221f6…` = the #1182
candidate binary, source-identical to master: `git diff 3bf6ad9e b8598752 -- src crates
scripts/bench_cells` is empty), candidate = this branch (code + tests `5e64e16c`, fixture
`52cfa938`, binary `ca5298b4…`, the committed tree's build), llama.cpp `ca3d5a3e1` (binary
`ba18aeb9…`). Page cache was dropped before the formal 7-cell window
(`~/.cache/minfer/1185/bench-gb10-final/`); every cell admits its full plane set (0 skipped).

| cell | baseline tok/s | candidate tok/s | candidate/baseline | per-round range | llama tok/s | candidate/llama | planes skipped | bar ≥0.995 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **Qwen3-0.6B Q8_0** (primary) | 298.51 | **301.40** | **1.0097×** (+0.97 %) | 1.0085–1.0131× | 293.06 | 1.0285× | 0 | **PASS** (≥1.005 bar) |
| Qwen2.5-0.5B-Instruct Q4_K_M | 413.96 | 417.63 | 1.0089× (+0.89 %) | 1.0070–1.0096× | 397.23 | 1.0513× | 0 | PASS |
| Qwen3-0.6B Q4_K_M | 399.29 | 404.32 | 1.0126× (+1.26 %) | 1.0103–1.0138× | 367.79 | 1.0993× | 0 | PASS |
| Qwen2.5-7B-Instruct Q4_K_M | 54.91 | 55.04 | 1.0024× (+0.24 %) | 0.9998–1.0027× | 47.85 | 1.1501× | 0 | PASS |
| Qwen2.5-7B-Instruct Q8_0 | 31.28 | 30.84 | **0.9859×** (−1.41 %) | 0.9775–1.0039× | 31.02 | 0.9943× | 0 | **MISS**; recheck PASS (below) |
| Qwen3-8B Q8_0 | 28.72 | 28.85 | 1.0045× (+0.45 %) | 1.0003–1.0119× | 29.00 | 0.9948× | 0 | PASS |
| Qwen2.5-14B-Instruct Q4_K_M | 26.17 | 26.19 | 1.0008× (+0.08 %) | 0.9936–1.0131× | 24.20 | 1.0821× | 0 | PASS |

Seven of the eight pre-registered checks pass in the main window (the primary's two + five control
floors). The primary separates cleanly (`min(candidate) 301.09 > max(baseline) 298.67`), as do
0.5B Q4_K_M (417.05 > 414.73) and 0.6B Q4_K_M (403.47 > 400.16). Its token-time reduction
(1 − 1/1.0097 = 0.96 % of 3.350 ms = **−32.2 µs/token**) matches the census family delta
(−29.2 µs/token) within 3 µs. The 0.5B / 0.6B Q4_K_M cells gain ~+0.9–1.3 %; the large controls
are positive but inside run noise, as expected from a ~29–50 µs saving on 18–38 ms tokens
(7B Q4_K_M +0.24 %, 8B +0.45 %, 14B +0.08 %).

**The 7B Q8_0 control miss and its recheck.** The main window's 7B Q8_0 cell read baseline 31.28
tok/s (rounds 31.55, 31.40, 30.75, 31.06, 31.28; range 30.75–31.55) against candidate 30.84
(rounds 30.84, 30.81, 30.87, 30.82, 30.87; range 30.81–30.87), so the ratio 0.9859× missed the
≥0.995 control bar. The baseline arm was the outlier. Its baseline/llama ratio 1.0085× (faster
than llama) is out of line with record 232's 0.9888×, the earlier window's 0.9921× and the
recheck's 0.9917×, while candidate/llama (0.9943×) matches all of them (0.9922×, 0.9931×,
0.9969×). The 7B Q8_0 cell was re-run in a fresh clean-window recheck
(`~/.cache/minfer/1185/bench-gb10-final-7bq80-recheck/`, page cache dropped, same binaries):
baseline **30.80** → candidate **30.96 = 1.0052×** (per-round 1.0010–1.0062×, separated
`min(candidate) 30.81 > max(baseline) 30.85`; llama 31.06; planes 394/0 both arms). The miss does
**not** reproduce. The main-window verdict stays a recorded miss, and the recheck is the cell's
second measurement. A #1185 kernel effect of −1.4 % is also physically impossible: the fused
epilogue removes ~29 µs/token from a 32.4 ms token (~+0.09 %).

A first 6-cell window plus a supplementary 7B Q8_0 cell (`~/.cache/minfer/1185/bench-gb10/` and
`bench-gb10-7bq80/`) ran earlier on binary `27ad0e39…`, which was built from the code commit's
source before a rustfmt-only reflow of the Rust files (the committed tree rebuilds to
`ca5298b4…`; the token streams are identical apart from formatting/trailing commas). It is kept as
corroboration: primary 297.87 → 300.46 = 1.0087×, 0.5B 1.0110×, 0.6B Q4_K_M 1.0106×, 7B Q4_K_M
1.0011×, 7B Q8_0 1.0010×, 8B 1.0035×, 14B 1.0038×, all 8 bar checks passing. The formal window
above is the committed-tree binary `ca5298b4…`.

**Greedy identity** (`~/.cache/minfer/1185/bench-gb10-final/identity/`): Qwen3-0.6B Q8_0 (134
prompt tokens, 20 generated) and Qwen2.5-0.5B Q4_K_M (155 tokens, 20 generated) produce the same
token string on baseline, candidate and `MINFER_NO_DECODE_A_FUSE=1` (sha256 `04c38178…` and
`581f1aff…`).

**nsys decode census** (`~/.cache/minfer/1185/bench-gb10-final/nsys/`, `--cuda-graph-trace=node`,
`bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`, 34 forwards; both binaries pinned):

| family | baseline inst / µs/token | candidate inst / µs/token | Δ |
|---|---:|---:|---:|
| `gqa_attn_split_combine` | 952 / 62.14 | 952 / **69.20** | +7.06 µs (the quantize work) |
| `quantize_q8_0_pad40` | 952 / 36.30 | 0 / 0 | **−36.30 µs** |
| combine + quantize | 1,904 / **98.44** | 952 / **69.20** | **−29.24 µs (−29.7 %)** |
| `rms_norm_quant_pad40` | 1,938 / 106.41 | 1,938 / 109.22 | +2.8 µs (pass clock drift) |
| total kernel time | 13,566 / **3,218.7** | 12,614 / **3,264.5** | +45.8 µs (pass clock drift) |

Launch counts are identical outside the removed quantize (`expect` PASS on both cases: 13,566 and
12,614 total, combine 952, rms 1,938, quantize 952 → 0; `q8_0_q8_mmvq` 1,938, `q8_0_p32_q8_mmvq`
1,904, `attn_norm_rope_store_f32` 952, `gqa_attn_split_partial` 952, `gqa_attn_split_partial_hybrid`
952, `add_f32` 1,904, `swiglu_quant_pad40` 952, `f32_bits_to_i32` 136, `embed_rows_q8_0` 34 all
unchanged). The pre-registered census bar (combine + remaining quantize **< 99.5 µs/token**,
expected ≈ 67–78) measured **69.20 µs/token**. The candidate's nsys pass ran with a lower GPU
clock: every family reads 2–4 % slower (e.g. `q8_0_q8_mmvq` 2,081.0 → 2,130.4 µs, `rms` +2.8 µs,
`add_f32` +2.0 µs), which is why total kernel time moves +45.8 µs there while the e2e token time
falls 32.2 µs. The earlier pass (`~/.cache/minfer/1185/bench-gb10/nsys/`) measured the same family
delta (98.43 → 69.10 µs/token) with total 3,213.6 → 3,189.0 µs/token (−24.6 µs) at
baseline-equal clocks. The family-level bar passes in both passes.

## 5. Verification — tests, mutations, suites, A2000

- **New parity gate**: `cargo test --release --features cuda --lib
  cuda_decode_attn_output_pad40_fused_bitwise -- --test-threads=1` — **1 passed / 0 failed** on GB10
  and on the A2000 (7 (nh, hd, KV-layout) cases; `o` bits, pad40 bytes and q8_0 MMVQ bits); the new
  eligibility-map test (`decode_attn_output_pad40_map_requires_strict_consumer_window`) is **1/0** on
  both boxes too.
- **Mutations** (`~/.cache/minfer/1185/logs/mutations.log`; one-line kernel edits, the new parity
  gate run, the good source restored after each):
  - **M1 lane payload offset** (`dst[4 + lane]` → `dst[4 + ((lane + 1) & 31)]`):
    **FAILED 0/1** (rc=101), `nh=16, hd=128, layout=1: fused attention-output pad40 q8 bytes
    differ`.
  - **M2 warp→block map** (`h * (hd >> 5) + warp` → `h * (hd >> 5) + (warp ^ 1)`):
    **FAILED 0/1** (rc=101), same assertion.
  - **M3 integer sum tree** (`for (off = 16; off > 0; off >>= 1)` → `off > 16` on the sum loop):
    **FAILED 0/1** (rc=101), same assertion.
  - **M4 amax tree** (`for (off = 16; off > 0; off >>= 1)` → `off > 16` on the amax loop):
    **FAILED 0/1** (rc=101), same assertion.
  - **Restore**: good source rebuilt and the gate re-run green (1/0, rc=0); `attention_decode.cu`
    clean against the commit.
- **compute-sanitizer**: `--tool memcheck` on the two new tests — **1 / 0** each, **0 errors**
  (rc=0; both tests run individually).
- **GB10 CUDA suite**: `scripts/cuda_test.sh --no-fail-fast` — engine lib **738 / 0 / 23**, all
  targets **952 / 0 / 64** (CLI bin 168/0/35, integration 46/0/6 unchanged; +2 are the two new
  tests); `MINFER_TEST_ISSUE162=1 scripts/cuda_test.sh issue162` **5 / 0** and the launch audit
  stays at **201 / 201** sites (`tests/fixtures/cuda_launch_sites.tsv` matches).
- **GB10 real-model gates**: `FEATURES=cuda PARALLEL=0 scripts/real_model_gates.sh` — **35 / 0** on
  the default 0.5B config and **35 / 0** with
  `MINFER_BATCH_TEST_MODEL=~/.cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf`.
- **A2000 (nuc11btmi7, x86_64, CUDA 12.8.93, sm_86, A2000 UUID pinned)**:
  `scripts/cuda_test.sh --no-fail-fast` — engine lib **740 / 0 / 24**, all targets **954 / 0 / 65**
  (CLI bin 168/0/35, integration 46/0/6); both new tests **1 / 0**; real-model gates **35 / 0**
  default and **35 / 0** Qwen3 override (log `~/.cache/minfer/1185/logs/a2000-run.log`, binary sha
  `70d313e0…`).
- **CPU**: no CPU source changed and both new tests are `cuda`-gated, so the CPU unit rows are
  unchanged (GB10 743/0/49, x86_64 745 by CI derivation, macOS 780 derived).
- **Formatting / docs**: `rustfmt` 1.97.1 clean; `check_anchor_drift.py origin/master` 0 stale
  (69 anchors repointed across 10 docs); `check_doc_pins.py` 16/16; links, hashes (+ selftest), line
  anchors, counts, includes, copies, citations, status, baselines, support matrix, env vars, ADR,
  dead-code, source layout, `build_book` + book links/coverage, `check_figures --strict` (52
  figures, 0 errors), `git diff --check`, `scripts/classify_changes.py --selftest` — green.

## 6. README refresh, ledger and scope

- **README Performance rows**: the seven rows the window covers are refreshed from the formal
  window (the 7B Q8_0 row from its recheck): Qwen2.5-0.5B Q4_K_M decode 411.2 → **417.6 tok/s**
  (1.034× → **1.051×** llama 397.2), Qwen3-0.6B Q8_0 298.1 → **301.4** (1.022× → **1.028×** llama
  293.1), Qwen3-0.6B Q4_K_M 397.6 → **404.3** (1.068× → **1.099×** llama 367.8), Qwen2.5-7B Q4_K_M
  54.9 → **55.0** (1.137× → **1.150×** llama 47.9), Qwen2.5-7B Q8_0 30.9 → **31.0** (0.992× →
  **0.997×** llama 31.1, recheck window), Qwen3-8B Q8_0 28.8 → **28.9** (0.995× → **0.995×** llama
  29.0), Qwen2.5-14B Q4_K_M 26.2 → **26.2** (1.083× → **1.082×** llama 24.2). The README absolute
  tok/s moved by at most +1.6 % (0.5B 411.2 → 417.6) because those values were measured on earlier
  trees; the formal #1185-only deltas are the A/B table above. The ratio moves mix the kernel gain
  and same-window llama drift (e.g. 7B Q4_K_M llama 47.9 vs 48.3 in record 232, 0.5B 397.2 vs
  397.9); README states the same-window rule. Prefill columns and the other five rows are
  untouched. `docs/assets/readme-performance.svg` was regenerated for the seven decode rows (axis
  mapping unchanged; aria-label + source footer `records 216/218/219/226/228/232/233` updated) and
  rendered in headless Chromium (`~/.cache/ms-playwright/chromium_headless_shell-1234`) at 1120 CSS
  px, 2× DPR in light and dark modes (`~/.cache/minfer/1185/svg/{light,dark}.png`): all 12 rows,
  labels and the parity line read cleanly, no overlap. `check_figures.py --root . --strict` passes.
- **README prose**: the window list is now eight windows (record 233 contributes its main seven-cell
  window and a 7B Q8_0 control recheck); the record-233 window is attributed to the seven decode
  cells (superseding the record-232 values for the four rows it had refreshed); the decode narrative
  lists Qwen3-0.6B Q8_0 as ahead (1.028×) and 8B/7B Q8_0 as behind (0.995×/0.997×); the figure
  alt-text range is 0.99–1.15×; the tolerance note adds #1185 to the bitwise-by-construction list
  and reports the bar verdicts honestly (7/8 main-window bars + recheck PASS); the decode-path
  paragraph gains the fused attention-output sentence.
- **Also fixed**: `docs/cuda_optimization_steps/index.md` row 232's unfilled `@@A2000SUITE@@`
  placeholder (filed as [#1186](https://github.com/yusiwen/minfer/issues/1186); now `A2000 738/952`).
- **Tolerance class**: none added — the change is bitwise (parity gate §5); no f32/q8/MMVQ output
  changed, and no `MINFER_*` knob, env var, launch site, plane, support-matrix row or ADR changed.
- **Scope**: `src/cuda/kernels/attention_decode.cu` (combine epilogue + launchers),
  `src/cuda/methods/attention.rs`, `src/graph/cuda_backend.rs`, `src/cuda/issue162_tests/sites.rs`,
  two new CUDA tests, `scripts/bench_cells/1185-attn-q8-gb10.toml`, docs (record, README + SVG,
  SUMMARY/index, TEST-BASELINES + toml, 69 repointed anchors across 10 docs, walkthrough 08/15 pins,
  CUDA_OPTIMIZATION, CUDA-DECODE-CAMPAIGN). No change to the split/partial chain, the combine
  reduction order, the `MmqCache` or any caller. The #1157 branch (`fix/1157-c4-pre-divergence`) was renumbered to record 234.

## 7. Follow-ups and lessons

- **Follow-ups**: (a) the remaining Qwen3-0.6B decode non-weight families after this record are
  `gqa_attn_split_partial*` (952 + 952 launches, 78.6 µs/token combined), `attn_norm_rope_store_f32`
  (952, 81.1 µs/token), `add_f32` (1,904, 47.3 µs/token) and `swiglu_quant_pad40` (952, 37.5
  µs/token); the Qwen3 Q8_0 gap stays tracked on #1135/#1142. (b) `od = 1024` residual on #1151 and
  #1170 (A2000 7B prefill) are unchanged. (c) The A2000/Turing side is suite + gate verified only
  (no A2000 decode benchmark). (d) The remaining README rows (Qwen3-4B Q8_0/Q4_K_M, 7B Q5_K_M,
  7B Q4_0, 8B Q4_K_M) predate this window; a full 24-cell README window stays a separate campaign
  task.
- **Lessons**:
  1. **A metadata plane + strict consumer window is the whole fuse.** The kernel edit is 20 lines.
     The load-bearing part is the `set_fused_a_map` gate mirroring the decode-MMVQ dispatch arms
     (weight type, shape floors, opt-outs, `in_dim == n_head*hd`, `hd % 32 == 0`, contiguous
     consumer window) and the `MmqCache` record cleared at the Attn node's start. Without the
     dispatch mirror an unfused consumer would read a stale/missing plane.
  2. **A bitwise epilogue needs no tolerance class.** Exact max via an order-free tree, exact
     integer sum, element-local `rintf`/clamp and the standalone kernel's `d`/`di` expressions make
     all 7 parity cases byte-equal by construction. The 7-case gate (including hd 64 and packed
     q8_0 KV, which pass through the same combine) is a proof of the lane map, not a tolerance
     check.
  3. **The microbench predicted the e2e to within a few microseconds.** Captured-graph replay
     measured −25.0 µs/token at 0.6B. The census measured −29.24 µs/token (real graph launch
     overhead makes the fused combine 2.47 vs 2.40 µs and the standalone quantize 1.30 vs 1.35 µs).
     The A/B token time fell −32.2 µs/token. Reporting all three numbers makes the chain auditable.
  4. **A bar miss on a control needs a recheck and a verdict, not a rewrite.** The 7B Q8_0 control
     missed its ≥0.995 bar in the formal window because its baseline arm read an outlier 31.28
     tok/s (range 30.75–31.55) while the candidate held 30.84 and candidate/llama matched every
     adjacent window. The clean-window recheck separated at 1.0052×. The record keeps the miss in
     the main-window table and adds the recheck rather than replacing the window.
  5. **Provenance beats convenience.** A first window was run on a binary built before a
     rustfmt-only reflow of the Rust edits (token streams identical apart from formatting/trailing
     commas, but a different binary hash). It was superseded by the committed-tree window
     (`ca5298b4…`) rather than reported with a caveat, so the recorded binary hash is reproducible
     from the tagged commit.

← [232 · #1182: decode `rms_norm_quant_pad40` one-pass fusion + hidden-dim block](./232-rms-norm-quant-pad40-one-pass.md) ·
