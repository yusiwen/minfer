# 195 · #1074 0.5B tail residual — mode-1 tail producer fusion + alignment-aware walign-8 staging (A2000 accepted)

> **Result**: GB10 now clears the ≥1.0× target on **all three** 0.5B cells: **Q4_0 28,745.8 →
> 31,068.3 tok/s (1.0588× llama, +8.1 % over #1068)**, **Q4_K_M 26,930.7 → 29,661.8 (1.0538×,
> +10.1 %)**, **Q5_K_M 31,672.9 → 31,949.4 (1.1542×, +0.9 %)**; 5 strict alternating `pp2048`
> rounds (f16 KV), 0 bar misses, identity unchanged. On the **A2000** the same change lifts
> **Q4_0 15,034.0 → 15,982.2 (0.9279×, +6.3 %)**, **Q4_K_M 14,058.8 → 14,947.2 (0.9320×,
> +6.3 %)**, **Q5_K_M 14,488.1 → 14,726.2 (0.9319×, +1.6 %)**, from 0.4735× / 0.4812× / 0.3034×
> before #1068. The A2000 0.95 bar is still missed by 1.8–2.2 %; per #1074's acceptance this is **accepted and
> documented** (the residual is the odd-row 8-B staging, the generic partial last k-tile, the
> attention-output prepass and per-k-tile tail overhead on Ampere — not a functional blocker).
> The two levers: (P3) the fused RMSNorm/SwiGLU pad40 producers write the padded `nchunk_pad`
> plane and the legacy raw-NB mode-1 map admits whole 32-value block tails (mode 2 stays
> whole-256); and a `TAIL8` kernel specialization for the 8-mod-16 row stride of Q4_0/Q5_0 tails
> loads 16 B on the aligned rows, two uint2 only on odd rows, leaving full-256 codegen untouched.
> Validation: tail parity and the tail-fusion test pass on GB10 and A2000; identity hashes
> unchanged; GB10/A2000 0.6B/7B regression pass (0.9928–1.0047× GB10, 0.9975–1.0014× A2000, all
> ≥0.99); full GB10 suite 687 / 0 / 22 (901 / 0 / 63); both tail-fusion mutations fail the new
> test. **Date**: 2026-12-19. **Boxes**: `dgxspark` (GB10, CUDA 13.0) and
> `nuc11btmi7` (A2000, CUDA 12.8.93). **Baseline**: `2de1b58` (post-#1068 master). **Candidate**:
> this PR's branch (GB10 binary `5676e552…`, A2000 `b709234d…`). **Fixtures**:
> `1074-05b-attrib-nuc11.toml`, `1074-regression-nuc11.toml`, `1068-05b-tail-gb10.toml`,
> `1068-regression-gb10.toml`.
>
> **Update 2026-12-21 (#1084, record [199](./199-pad40-attn-output-tail-fusion.md))**:
> the 24-per-pass attention-output prepass listed as residual above is now fused
> for the 0.5B 896 width too. Pure-legacy Q4_0/Q5_0/Q5_1 drop **48 → 0**
> `quantize_q8_0_pad40_t` launches over two passes; mixed HF Q4_K_M/Q5_K_M drop
> **72 → 24**. GB10 0.5B cells gain +1.45–1.82 % and A2000 +1.21–1.44 % over
> this record's baseline; the llama-relative residual numbers above stay the
> historical record.
>
> **Update 2026-12-21 (#1087, record [200](./200-mixed-attn-norm-producer-fusion.md))**:
> the mixed HF residual is now fused too: a strict mode-1 legacy+Q8_0 producer
> window removes the 24 q/k prepasses over two passes (**24 → 0**) and
> `rms_norm_f32` 24 → 0, but the wall gain is only 0–0.35 % and the ≥1.010
> mixed-cell bar was missed on A2000 (accepted with attribution). The
> 72 → 24 measurement above stays the historical record.

## 1. Attribution — where the 0.5B gap was

A2000 six-arm fixture (`nuc11btmi7`, llama `ca3d5a3e1`, 5 alternating rounds, 90 runs, 0
failures): pre-#1068 `4ffc4bd` binary `61019303…`, current `#1068` binary `029e719e…`, p1only
(`MINFER_MMQ_Q80_PAD48=0`), p2only (`MINFER_MMQ_RAW=0`), generic (both off).

| 0.5B cell (A2000) | pre `4ffc4bd` | current (#1068) | p1only | p2only | generic | current/llama |
|---|---:|---:|---:|---:|---:|---:|
| Q4_0 | 8,139.7 (0.4735×) | **15,034.0** | 15,023.0 | 6,537.1 | 6,508.4 | **0.8746×** |
| Q4_K_M | 7,690.1 (0.4812×) | **14,058.8** | 13,974.9 | 5,068.1 | 5,060.4 | **0.8796×** |
| Q5_K_M | 4,741.9 (0.3034×) | **14,488.1** | 14,406.7 | 3,549.3 | 3,542.4 | **0.9269×** |

**P1 (legacy raw-NB tail) is essentially the whole #1068 gain**, while P2 (Q8_0 panel tail) is
≤0.5 % and p2only ≈ generic. The remaining A2000 gap is 7–12 %.

**Standalone-prepass share (nsys, `pp2048`, current #1068 binary):**

| kernel / metric | GB10 Q4_0 | GB10 Q5_K_M | A2000 Q4_0 | A2000 Q5_K_M |
|---|---:|---:|---:|---:|
| `quantize_q8_0_pad40_t` (prepass) | 7.03 ms / 5.0 % | 7.16 ms / 5.7 % | 12.29 ms / 4.4 % | 12.32 ms / 4.5 % |
| `rms_norm_f32` | 3.09 ms / 2.2 % | 3.16 ms / 2.5 % | 6.39 ms / 2.3 % | 6.41 ms / 2.4 % |
| `swiglu_quant_f32_t` (already fused) | 26.95 ms / 19.1 % | 26.93 ms / 21.3 % | 27.69 ms / 10.0 % | 27.62 ms / 10.2 % |
| `mmq_raw_nb_bt_kernel` (all raw NB) | 84.48 ms / 59.7 % | 51.38 ms (q5_1) | 182.53 ms / 66.0 % | 132.37 ms (q5_1) |
| q8_0 panel tail (`wide_nt` + `a_swz`) | — | 0.77 + 0.44 ms | — | 1.24 + 0.97 ms |

Of the 71 prepass launches/pass, ~23 are q/k/v from `attn_norm`, ~24 are gate/up from `ffn_norm`,
~24 are `attn_output` (attention output, with no RMSNorm/SwiGLU producer) and the tail layer.
Fusing the first two groups (mode 1) is the lever; attention-output fusion remains out of scope.
On GB10 the Q5_K_M raw kernel uses the q5_1 arm (row stride 672 B, 16-B aligned), while Q4_0/Q5_0
tails have a 504/616 B row stride (8-B aligned), which is the alignment clue behind the staging
change.

## 2. Implementation

**P3 — mode-1 tail producer fusion** (`mmvq_aquant.cu`, `mmq_quant.rs`, `cuda_backend.rs`):

- `rms_norm_quant_f32_t` and `swiglu_quant_f32_t` take `nchunk_pad` (8-chunk KDR tiles), write
  the same padded `[ntb][nchunk_pad]` plane as `quantize_q8_0_pad40_t`, and zero-fill the tail
  chunks and padded token rows. The host functions `rms_norm_quant` / `swiglu_quant` size the
  scratch with the padded stride; the cache key/validation already used the padded need.
- `legacy_raw_group_ready` and the fused producer dispatch accept `dim % 32 == 0` (whole-32-value
  block), so tail shapes enter the mode-1 fused map. Q5_K/Q4_K/Q6_K full-256 handling is
  unchanged.
- **Mode 2 stays whole-256**: weight registration (`id % 256`), `kquant_skip_consumer_ready`
  (`in_dim % 256`) and `nb_bt_only` are untouched. A tail producer is therefore always mode 1
  and writes its f32 output; the dead-write cache guard is unchanged.
- New liveness sites `cuda_mmq_a_fuse_rms` / `cuda_mmq_a_fuse_swiglu`. The existing
  `legacy_skip_map_and_mode2_execution_match_mode1` test gained id=896 RMSNorm and SwiGLU cases
  (mode-1 fused, f32 written, output bit-identical to the mode-0 unfused control, mode 2 degrades
  to 1), and the issue162 launcher-site test passes the new argument.

**Staging — alignment-aware full-tile copy for Q4_0/Q5_0 tails** (`mmq_nb.cu`):

- 28-block rows are 504 B (Q4_0) / 616 B (Q5_0), so they are 8- not 16-B aligned; even and odd
  rows alternate 16/8-B alignment. The previous walign-8 fallback copied every row as uint2.
- A `TAIL8` kernel template specialization (`LEG` 1/3 only, selected at launch when
  `nchunk * BBLK % 16 == 8`) loads uint4 on the 16-B-aligned rows and two uint2 only on odd rows;
  full-256 shapes keep the pre-#1074 instantiation unchanged. This mattered: an unguarded runtime
  branch cost ~3 % on Q5_K_M (LEG 4) and ~1.6 % on 7B Q4_0 (LEG 1) through codegen, and both are
  back at parity with the specialization. A2000 nsys after P3+staging: raw NB 182.53 → 168.32 ms
  (−7.8 %), prepass 12.29 → 4.23 ms, `rms_norm_quant_f32_t` 12.40 ms (new), total GPU time
  138.0 → ~130.6 ms/pass.

## 3. GB10 results

5 strict alternating `pp2048` rounds, f16 key-value (KV) cache, `minfer_n=0`, llama `ca3d5a3e1`;
45 rounds, `command_failures=0`, `provenance_failures=0`, `bar_misses=0` (binary `5676e552…`):

| cell | #1068 (P1+P2) | P3 only | **#1074 final** | final rounds | vs llama | vs #1068 |
|---|---:|---:|---:|---|---:|---:|
| Q4_0 | 28,745.8 | 29,048.4 | **31,068.3** | 31,119.6, 30,873.9, 31,068.3, 31,044.5, 31,184.6 | **1.0588×** | **+8.1 %** |
| Q4_K_M | 26,930.7 | 27,256.1 | **29,661.8** | 29,661.8, 29,680.4, 29,765.2, 29,525.7, 29,187.7 | **1.0538×** | **+10.1 %** |
| Q5_K_M | 31,672.9 | 31,928.0 | **31,949.4** | 31,973.0, 32,390.8, 31,944.4, 31,949.4, 31,568.0 | **1.1542×** | **+0.9 %** |

The llama medians are 29,342.2 / 28,148.1 / 27,680.2 and the generic medians 11,995.3 / 9,691.8 /
6,985.8. The staging change is the large GB10 gain on Q4_0/Q4_K_M; P3 alone was +1.1 % / +1.2 %
(and +0.8 % Q5_K_M). The unguarded Q5_K_M variant read 30,904.8 (−3.2 %), and the `TAIL8` split
restores it.

## 4. A2000 results and accepted residual

Same fixture on `nuc11btmi7` (A2000 sm_86, CUDA 12.8.93; binary `b709234d…`; 45 rounds):

| cell | pre-#1068 | #1068 | **#1074 final** | final rounds | vs llama | vs #1068 |
|---|---:|---:|---:|---|---:|---:|
| Q4_0 | 8,139.7 | 15,034.0 | **15,982.2** | 16,081.9, 16,012.1, 15,982.2, 15,894.2, 15,896.6 | **0.9279×** | **+6.3 %** |
| Q4_K_M | 7,690.1 | 14,058.8 | **14,947.2** | 14,998.5, 14,944.5, 14,947.2, 14,907.8, 14,969.1 | **0.9320×** | **+6.3 %** |
| Q5_K_M | 4,741.9 | 14,488.1 | **14,726.2** | 14,763.2, 14,771.8, 14,720.0, 14,714.7, 14,726.2 | **0.9319×** | **+1.6 %** |

The llama medians are 17,224.2 / 16,038.6 / 15,802.6 and the generic medians 6,561.1 / 5,103.1 /
3,593.5. All three remain 1.8–2.2 % below the pre-registered 0.95 bar (the fixture records 3 bar
misses). **Accepted per #1074** ("Accept-and-document is also allowed if the residual is judged
Ampere geometry"): the residual is the odd-row 8-B staging on Q4_0/Q5_0, the generic partial last
k-tile (staging + sds still iterate all KDR slots), the 24-per-pass attention-output prepass
(~2.1 ms/pass), and per-k-tile tail overhead on Ampere. Candidates for a future ticket are
warp-shuffle 16-B staging for odd rows, a partial-tile staging path, flash-attention (FA)
epilogue output quantization, and mixed legacy+q8_0 producer fusion. None is a
default/gate/format change; GB10's target is met.

## 5. Validation

- **Tests** (GB10 and A2000): `cuda_prefill_mmq_parity` passes with the tail shapes and full-256
  cases; `legacy_skip_map_and_mode2_execution_match_mode1` passes, including the new id=896
  RMSNorm/SwiGLU mode-1 fused cases (f32 written, bit-identical to mode-0 unfused, mode 2
  degrades to 1) and the `legacy_raw_group_ready`/skip-map assertions.
- **Mutations**: (1) `legacy_raw_group_ready` back to `in_dim % 256` makes the test fail at
  `id=896 must enter the mode-1 fused map`; (2) fused dispatch back to `dim % 256` makes it fail
  at `id=896 fused RMSNorm producer did not run`. Restored, it passes (0.31 s). The earlier
  unguarded staging branch was caught by the 7B Q4_0 regression (0.9843×) and fixed by the
  `TAIL8` specialization (0.9957×); the staging alignment itself is pinned by the tail parity
  shapes (504-B row stride, bitwise equality).
- **Identity** (155 prompt tokens, 20 greedy tokens, current vs generic): 0.5B Q4_0
  `c2d974c5…`, Q4_K_M/Q5_K_M `581f1aff…` on GB10 and A2000 — unchanged.
- **Regression** (pre/post A/B, 5 rounds, `≥0.99` bar; baseline = #1068 master binary `3c9fdd4d…`,
  current = final `5676e552…` GB10 / `b709234d…` A2000):
  - GB10: Q4_0 1.0047× (26,695.5→26,820.4), Q4_1 1.0036× (26,402.9→26,498.7), Q5_0 0.9956×
    (25,729.8→25,616.9), Q5_1 0.9928× (25,338.2→25,155.4), 0.6B Q5_K_M 1.0006×
    (22,228.9→22,242.6), 7B Q4_0 0.9957× (3,895.9→3,879.1) — all ≥0.99.
  - A2000: 0.6B Q4_0 0.9993× (12,496.6→12,488.5), Q5_0 1.0002× (11,764.7→11,767.4), Q5_1 1.0014×
    (11,496.4→11,512.4), Q5_K_M 0.9975× (11,268.0→11,240.3), 7B Q4_0 0.9997× (1,426.4→1,426.0) —
    all ≥0.99.
  - The unguarded staging variant measured 0.9843× on GB10 7B Q4_0; the TAIL8 specialization
    restores it to 0.9957× (and Q5_K_M from 30,904.8 to 31,949.4 tok/s).
- **Suites**: GB10 full CUDA suite **687 / 0 / 22** engine lib, all targets **901 / 0 / 63**
  (15 targets; unchanged counts). A2000 ran targeted parity, tail-fusion tests, fixture/identity
  and regression; the full A2000 suite was not re-run, since parity/tail-fusion cover the new
  code on sm_86. `check_dead_code_oracle --config cpu` PASS; `bench_matrix --selftest` 0 failures.
- **Harness**: `bench_matrix --selftest` parses all four #1068/#1074 fixtures, 0 failures.

## 6. Scope and follow-ups

- No default, gate, format or layout contract change; no new resident weight plane. Mode 2 tail
  support, Q8_0-panel tail producer fusion, attention-output fusion and mixed legacy+q8_0 fusion
  are not included.
- GB10: all three 0.5B cells clear the ≥1.0 target (1.054–1.154×); Q5_K_M's `TAIL8` guard
  preserves whole-256 codegen (7B Q4_0 regression fixed to 0.9957×).
- A2000: 0.928–0.936× accepted (from 0.474/0.481/0.303× pre-#1068; 6.3–6.7 % over #1068 for
  Q4_0/Q4_K_M, +2.0 % Q5_K_M); residual attribution in §4; #1074 closes with this record.
- #1068 stays closed; #1069/#1070/#1071/#1072 are unaffected.
- Artifacts: `/tmp/bench-1074-a2000/` (attribution), `/tmp/bench-1074-p3-*`, `-p3b-*`, `-p3c-*`,
  `-p3d-*`, `/tmp/bench-1074-reg-*`, `/tmp/a845/1074-*`, `/tmp/1074-*`.

<- [194 · #1068 0.5B tail raw-NB + Q8_0 panel](./194-05b-tail-raw-nb.md) · [Index](./index.md) ·
[#1074](https://github.com/yusiwen/minfer/issues/1074)
