# Performance

This page records the current CUDA numbers, how they were measured, and where
each value comes from. For the short version, see the
[README Performance summary](https://github.com/yusiwen/minfer/blob/master/README.md#performance).
Raw medians and commands live in the
[optimization records](./cuda_optimization_steps/index.md). Update this page and
the README table in the same change.

## CUDA — NVIDIA GB10 (DGX Spark, sm_121), default path (2027-01-01)

### Current results

| Model | Prefill pp2048 | vs llama.cpp | Decode tg128 | vs llama.cpp | Weights+planes |
|-------|------------------|--------------|----------------|-----------------|----------------|
| Qwen2.5-0.5B-Instruct Q4_K_M | 31,488 tok/s | 1.129× (llama 27,878) | 430.7 tok/s | 1.099× (llama 391.8) | 0.93 GiB |
| Qwen3-0.6B Q8_0 | 28,411 tok/s | 1.234× (llama 23,019) | 315.7 tok/s | 1.048× (llama 301.1) | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 29,720 tok/s | 1.324× (llama 22,449) | 413.2 tok/s | 1.134× (llama 364.5) | 1.20 GiB |
| Qwen3-4B Q8_0 | 6,122 tok/s | 1.134× (llama 5,397) | 55.5 tok/s | 1.039× (llama 53.4) | 15.91 GiB |
| Qwen3-4B Q4_K_M | 6,305 tok/s | 1.235× (llama 5,105) | 91.2 tok/s | 1.161× (llama 78.6) | 5.89 GiB |
| Qwen2.5-7B-Instruct Q4_K_M | **4,120 tok/s** | **1.196×** (llama 3,445) | **55.4 tok/s** | **1.165×** (llama 47.5) | 11.81 GiB |
| Qwen2.5-7B-Instruct Q5_K_M | 3,697 tok/s | 1.094× (llama 3,380) | **43.8 tok/s** | **1.024×** (llama 42.8) | 8.23 GiB |
| Qwen2.5-7B-Instruct Q4_0 | 4,019 tok/s | 1.055× (llama 3,809) | 58.3 tok/s | 1.062× (llama 54.9) | 5.44 GiB |
| Qwen2.5-7B-Instruct Q8_0 | 4,091 tok/s | 1.092× (llama 3,748) | 31.0 tok/s | 1.007× (llama 30.8) | 24.87 GiB |
| Qwen3-8B Q8_0 | 3,569 tok/s | 1.036× (llama 3,445) | 29.4 tok/s | 1.013× (llama 29.0) | 30.65 GiB |
| Qwen3-8B Q4_K_M | 3,753 tok/s | 1.169× (llama 3,211) | 50.5 tok/s | 1.097× (llama 46.1) | 11.52 GiB |
| Qwen2.5-14B-Instruct Q4_K_M | **2,039 tok/s** | **1.195×** (llama 1,706) | **26.2 tok/s** | **1.089×** (llama 24.1) | 26.34 GiB |

*Median throughput divided by llama.cpp (`ca3d5a3e1`) in the same window per
row; 1.00× = parity.*

Prefill is ahead of llama.cpp on every row (**1.036–1.324×**), and decode is
ahead on every row as well (**1.007–1.165×**). The highest decode ratio is
7B Q4_K_M at **1.165×**; 7B Q8_0 is just above parity at **1.007×**.

The Qwen3 rows (0.6B/4B/8B) exercise the per-head Q/K norm and decoupled head
geometry. At 0.6B, prefill is 1.234× / 1.324× ahead (Q8_0 / Q4_K_M) and decode is
1.048× / 1.134× ahead. Qwen3-4B prefill is 1.134× / 1.235× and decode
1.039× / 1.161×; Qwen3-8B prefill is 1.036× / 1.169× and decode
1.013× / 1.097× (Q8_0 / Q4_K_M).

### Reading the numbers

- **Window.** One benchmark session that measures minfer and `llama-bench` side
  by side. A ratio always compares the two engines inside the same window,
  because `llama-bench`'s absolute numbers change between sessions.
- **Optional weight plane.** A pre-expanded or rescaled copy of weights kept in
  GPU memory so a kernel reads a friendlier layout. It costs memory, has a raw
  fallback, and can be skipped under a memory budget. The records call a window
  **clean** when no optional plane was skipped (zero skips).
- **Record.** A numbered write-up under `cuda_optimization_steps/`. "Record 216"
  links to that write-up.
- **Cell.** One value in the results table.
- **Bar and floor.** A **bar** is a pass/fail threshold fixed before a run.
  "All N bars pass" means the run met every threshold. A **non-regression floor**
  is the minimum a check may hit without claiming a speedup. "Pre-registered"
  means the threshold was written down before the measurement. A **formal A/B**
  is the recorded before/after run the verdict applies to; the § references in
  the window notes point into that record.
- **Bitwise and tolerance class.** **Bitwise** means exactly equal to the
  reference. A **tolerance class** is a named, measured allowance for a result
  that cannot be bitwise, for example because a different accumulation order
  changes low bits. [ADR-0010](adr/0010-the-identity-gate-bitwise-by-default.md)
  sets the rule.
- **Control, identity, nsys census.** A **control** is an extra measured point
  that guards a related shape. An **identity** check compares outputs to show
  that a change did not move the result. An **nsys census** is a kernel-launch
  count captured with NVIDIA Nsight Systems. The **primary** result is the
  headline cell; controls guard the other shapes. A **launch census** is the
  same kind of count; when a record says the bar was the launch census, that
  count was the deciding check.

### Measurement protocol

Sixteen GB10 windows supply the results and controls below. All use the same
protocol:

- minfer at this tree (Rust 1.100.1, CUDA 13.0) versus `llama-bench` at
  `ca3d5a3e1`.
- Default env, f16 key-value (KV) cache, `n_ctx=4096`.
- Prefill is `pp2048` (no generation); decode is `tg128` from an empty KV
  context.
- Medians of 3 reps × 5 strict alternating rounds.

`Weights+planes` is resident CUDA weight memory (`memory_report.weights_bytes`):
raw weights plus optional planes. It excludes the KV cache, the activation pool
and scratch; GB10 does not expose peak VRAM through `nvidia-smi`.

### Where each value comes from

Each cell names the record that supplied the latest measurement for that row
and metric. The next section describes the windows and their pass/fail results.

| Model | Prefill | Decode | Weights+planes |
|-------|---------|--------|----------------|
| Qwen2.5-0.5B-Instruct Q4_K_M | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) | [record 237](cuda_optimization_steps/237-attn-split-live-sibling.md) | [record 228](cuda_optimization_steps/228-q4k-decode-dense-split-plane.md) |
| Qwen3-0.6B Q8_0 | [record 218](cuda_optimization_steps/218-positions-cells-i32-memo.md) | [record 245](cuda_optimization_steps/245-attn-split-fused-launch.md) | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| Qwen3-0.6B Q4_K_M | [record 218](cuda_optimization_steps/218-positions-cells-i32-memo.md) | [record 239](cuda_optimization_steps/239-packed-hybrid-regime.md) | [record 228](cuda_optimization_steps/228-q4k-decode-dense-split-plane.md) |
| Qwen3-4B Q8_0 | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) |
| Qwen3-4B Q4_K_M | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) | [record 237](cuda_optimization_steps/237-attn-split-live-sibling.md) | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) |
| Qwen2.5-7B-Instruct Q4_K_M | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) | [record 237](cuda_optimization_steps/237-attn-split-live-sibling.md) | [record 228](cuda_optimization_steps/228-q4k-decode-dense-split-plane.md) |
| Qwen2.5-7B-Instruct Q5_K_M | [record 219](cuda_optimization_steps/219-q5k-decode-shape-table.md) | [record 219](cuda_optimization_steps/219-q5k-decode-shape-table.md) | [record 219](cuda_optimization_steps/219-q5k-decode-shape-table.md) |
| Qwen2.5-7B-Instruct Q4_0 | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) | [record 237](cuda_optimization_steps/237-attn-split-live-sibling.md) | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| Qwen2.5-7B-Instruct Q8_0 | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) | [record 237](cuda_optimization_steps/237-attn-split-live-sibling.md) | [record 206](cuda_optimization_steps/206-q80-plane-consumer.md) |
| Qwen3-8B Q8_0 | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) | [record 244](cuda_optimization_steps/244-q80-concat-p32-plane.md) | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) |
| Qwen3-8B Q4_K_M | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) | [record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md) |
| Qwen2.5-14B-Instruct Q4_K_M | [record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) | [record 237](cuda_optimization_steps/237-attn-split-live-sibling.md) | [record 228](cuda_optimization_steps/228-q4k-decode-dense-split-plane.md) |

### Window notes

These sixteen windows supply the results and controls above. Each note gives the
window's candidate and base where the record lists them, its pass/fail result,
and what it superseded. Candidate and base are the two minfer builds; a
same-window llama entry is the llama.cpp reference measured in that session.

- **[Record 245](cuda_optimization_steps/245-attn-split-fused-launch.md)** refreshed
  the Qwen3-0.6B Q8_0 decode cell. The window had five controls, two identity
  checks, and an nsys census; it supersedes record 239's value for that row.
  - Candidate `b5b260ed` / binary `a21fba0f…`; base `904c5a83` / binary
    `daff87f3…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero
    optional-plane skips — 253/367/73/253/253/253 planes admitted.
  - All nine bars pass: primary 1.0118× baseline (bar ≥1.006), 1.0078×
    same-binary fusion (bar ≥1.004), 1.0485× llama; controls 1.0022–1.0154×.
  - The fused arm runs the 32 split partials in shared memory and the combine
    body in one block: nsys partial 952 → 0, combine 952 → 0, fused 0 → 952,
    total 9,758 → 8,806 (28 fewer launches/token). Identity identical on the
    134- and 1,912-token prompts (the latter crosses nkv = 1921 at token 9).
    The ratio stays 1.048× while the same-window llama moved to 301.1; both
    engines measured higher than the prior window.
- **[Record 244](cuda_optimization_steps/244-q80-concat-p32-plane.md)** refreshed
  the Qwen3-8B Q8_0 decode cell. The window had five controls, an identity check,
  and an nsys census. It supersedes record 234's value for that row.
- **[Record 239](cuda_optimization_steps/239-packed-hybrid-regime.md)** refreshed
  the two Qwen3-0.6B f16-KV control decode cells and added six opt-in q8_0-KV
  cells. The f16-KV controls supply the Qwen3-0.6B decode values in the table;
  these supersede record 237's values for those rows.
  - Candidate `cffaaf5c` + fixture `ce948f3d` / binary `efb768f3…`; base
    `e3cebbe0` / binary `e7f3f11b…`; same-window llama `ca3d5a3e1` / binary
    `ba18aeb9…`; zero optional-plane skips — 253/367/253/253/367/394/73/253
    planes admitted.
  - All eight bars pass: the two f16-KV controls at 1.0002× / 1.0006×; the
    opt-in q8_0-KV gain bars at 1.0070× (Qwen3-0.6B Q8_0 tg128), 1.0117×
    (Qwen3-0.6B Q4_K_M tg128), and 1.0081× (Qwen3-0.6B Q8_0 depth-2048) against
    296.17 / 388.70 / 241.20 tok/s baselines. The 7B Q8_0 q8_0-KV cell is
    1.0052×; controls are 1.0002–1.0009×.
  - The packed `gqa_attn_split_partial_hybrid_q8_0` family drops 952 → 0 launches
    and totals go 13,566 → 12,614 (Q8_0) / 15,470 → 14,518 (Q4_K_M); the packed
    1-warp family is unchanged. The identity check passes; the bar was the launch
    census; formal A/B in §4. A 1,912-token q8_0-KV crossing identity is
    identical through the packed re-capture (`6e5c6cbd…`).
- **[Record 238](cuda_optimization_steps/238-plane-rows-hint-key.md)** supplied
  prefill controls only: a staging-plane memory fix with no decode row.
- **[Record 237](cuda_optimization_steps/237-attn-split-live-sibling.md)**
  refreshed eight decode cells, added a Qwen3-0.6B Q8_0 depth-2048 decode cell,
  a `pp512` prefill control, and two greedy identity checks (one is the crossing
  identity). The eight cells are Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M,
  Qwen3-4B Q4_K_M, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M. The
  window also supplied the Qwen2.5-0.5B Q4_K_M empty-KV tg128 cell
  (430.7 tok/s, 1.099× llama). It supersedes record 236's values for the six
  cells record 236 refreshed.
  - Candidate `b39c0fd8` + fixture `4d4b5142` / binary `ada111f2…`; base
    `5bc36811` / binary `9c11e394…`; same-window llama `ca3d5a3e1` / binary
    `ba18aeb9…`; zero optional-plane skips — 367/253/253/471/396/3/394/628/73/253
    planes admitted.
  - All ten pre-registered bars pass: primary 1.0120× for Qwen3-0.6B Q4_K_M,
    1.0091× for Qwen3-0.6B Q8_0, and 1.0072× for depth-2048; controls
    0.9956–1.0048×; `pp512` 0.9956×. The bar was the launch census: the
    `gqa_attn_split_partial_hybrid` family drops 28 launches/token (`952 → 0`;
    36 on 4B, 48 on 14B), and the f16 incumbent family is unchanged. Both greedy
    identity checks pass; formal A/B in §4.
- **[Record 236](cuda_optimization_steps/236-unfused-swiglu-quant.md)**
  refreshed six decode cells (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0,
  Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M), added a `pp512` prefill
  control and two greedy identity checks. Record 237 refreshed all six again.
  - Candidate `40621e8d` + fixture `cefbbbde` / binary `4fc01b99…`; base
    `6dacaf16` / binary `cfc4779f…`; same-window llama `ca3d5a3e1` / binary
    `ba18aeb9…`; zero optional-plane skips — 73/253/396/3/394/628 planes
    admitted.
  - All seven pre-registered non-regression floors pass: Qwen2.5-7B Q8_0 tg128
    30.9 → 31.2 tok/s = 1.0074× baseline / 1.0055× llama; controls
    0.9989–1.0069×; `pp512` 1.0057×. The bar was the launch census:
    `quantize_q8_0_pad40` 29 → 1/token, 28 fewer launches, and `swiglu_f32`
    952 → 0 was replaced by `swiglu_f32_quant_pad40` 952. The identity check
    passes; formal A/B in §4.
- **[Record 235](cuda_optimization_steps/235-fusedqkv-mmq-preserve.md)**
  refreshed six decode cells (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0,
  Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M), added a `pp512` prefill
  control and two greedy identity checks. Records 236 and 237 refreshed these
  six again.
  - Candidate `7472c526` + fixture `05cac3b8` / binary `190a1373…`; base
    `c38e52f6` / binary `b0a13373…`; same-window llama `ca3d5a3e1` / binary
    `ba18aeb9…`; zero optional-plane skips — 73/253/396/3/394/628 planes
    admitted.
  - All seven pre-registered non-regression floors pass: Qwen2.5-7B Q8_0 tg128
    31.0 → 30.9 tok/s = 0.9977× baseline / 0.9954× llama; controls
    1.0005–1.0070×; `pp512` 1.0041×. The bar was the launch census:
    `quantize_q8_0_pad40` 56 → 29/token, 27 fewer launches, and no other family
    count changed. The identity check passes; formal A/B in §4.
- **[Record 234](cuda_optimization_steps/234-decode-residual-add-rms-fusion.md)**
  refreshed seven decode cells (Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M,
  Qwen2.5-7B Q4_K_M/Q8_0, Qwen3-8B Q8_0 and Qwen2.5-14B Q4_K_M) and added a
  `pp512` prefill control. Record 235 later refreshed six of those decode cells.
  The 7B Q8_0 row's numbers were from this window until record 235.
  - Candidate `71e3986f` + fixture `3c9f075a` / binary `b0a13373…`; base
    `65880449` / binary `ca5298b4…`; same-window llama `ca3d5a3e1` / binary
    `ba18aeb9…`; zero optional-plane skips — 73/253/367/394/396/506/628 planes
    admitted.
  - All eight pre-registered bars pass: primary 1.0094× (Qwen3-0.6B Q8_0 tg128
    301.31 → 304.15 tok/s = 1.0094× baseline / 1.0395× llama); controls
    0.9990–1.0256×; `pp512` 1.0026×. The identity check passes; formal A/B in §4.
- **[Record 233](cuda_optimization_steps/233-attn-output-pad40-fusion.md)**
  refreshed the seven decode cells (Qwen3-0.6B Q8_0, Qwen2.5-7B Q8_0,
  Qwen3-8B Q8_0, Qwen2.5-14B-Instruct Q4_K_M, Qwen2.5-0.5B Q4_K_M,
  Qwen3-0.6B Q4_K_M and Qwen2.5-7B Q4_K_M) of its main window and rechecked the
  7B Q8_0 control. Record 234 later refreshed those seven cells.
  - Candidate `5e64e16c` + fixture `52cfa938` / binary `ca5298b4…`; base
    `b8598752` / binary `8f3221f6…`; same-window llama `ca3d5a3e1` / binary
    `ba18aeb9…`; zero optional-plane skips — 253/73/367/396/506/628 planes
    admitted.
  - Qwen3-0.6B Q8_0 tg128 298.51 → 301.40 tok/s = 1.0097× baseline / 1.0285×
    llama; controls 1.0008–1.0126×. Seven of the eight pre-registered bars
    pass: the 7B Q8_0 control missed its ≥0.995 bar at 0.9859× on an outlier
    baseline arm, then passed a fresh clean-window recheck at 1.0052× with
    394 planes admitted / 0 skipped. The identity check passes; formal A/B in §4.
- **[Record 232](cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md)**
  refreshed the decode cells of Qwen3-0.6B Q8_0, Qwen2.5-7B Q8_0,
  Qwen3-8B Q8_0 and Qwen2.5-14B Q4_K_M. Record 233 later superseded all four.
  - Candidate `9bb38d5f` / binary `8f3221f6…`; base `1aabcfd6` / binary
    `c50c4477…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero
    optional-plane skips — 253/394/506/628 planes admitted; all 6 bar checks
    pass.
- **[Record 228](cuda_optimization_steps/228-q4k-decode-dense-split-plane.md)**
  refreshed the `Weights+planes` and decode cells of the four Q4_K_M rows
  (Qwen2.5-0.5B, Qwen3-0.6B, Qwen2.5-7B and Qwen2.5-14B). Record 237 later
  refreshed the 14B Q4_K_M decode cell.
  - Candidate `23ab0222` / binary `6f91e25a…`; base `0b6b53c` / binary
    `763fd66a…`; same-window llama `ca3d5a3e1` / binary `ba18aeb9…`; zero
    optional-plane skips — `q4k_dpl` 112/140/192/12 planes admitted on
    Qwen3-0.6B/7B/14B/0.5B; all 7 bars pass.
  - Formal: 7/7 bars; Qwen3-0.6B Q4_K_M tg128 382.54 → 397.64 tok/s = 1.0395×
    baseline / 1.0675× llama; controls 0.9997–1.0133×; the identity check passes;
    formal A/B in §4.
- **[Record 226](cuda_optimization_steps/226-qwen3-4b-8b-rows.md)** measured
  the four Qwen3-4B/8B rows. Record 237 later refreshed the Qwen3-4B Q4_K_M
  decode cell, and record 244 refreshed the Qwen3-8B Q8_0 decode cell.
  - Candidate `386551a` / binary `d23dc2cc…`; same-window llama `ca3d5a3e1` /
    binary `ecbf4d5b…`; zero optional-plane skips — 327/506/328/506 planes
    admitted (4B Q4_K_M/Q8_0, 8B Q4_K_M/Q8_0), none skipped.
- **[Record 221](cuda_optimization_steps/221-hd64-elem-4cell-attention.md)**
  moved the Qwen2.5-0.5B row's KV-depth-2048 decode step from 349.9 to
  371.1 tok/s = 1.0606× baseline / 0.9609× llama. It also measured #851's hd-64
  four-cell f16 attention body: f16 partial+combine 21.06 → 14.40 µs/layer and
  40-step max|Δlogit| 0.4898 versus the baseline body, with identical greedy
  output.
- **[Record 219](cuda_optimization_steps/219-q5k-decode-shape-table.md)**
  refreshed the Qwen2.5-7B Q5_K_M row. Candidate `8eb35cd` / binary
  `2dea89ed…`, adding #1110's Q5_K decode v1/v2 shape table on top of #1142;
  baseline `da779c4` / binary `d548ecb2…`.
  - Formal: 10/10 bars; 7B Q5_K_M tg128 43.8 tok/s = 1.0896× baseline / 1.0242×
    llama, crossing parity; Qwen3-0.6B Q5_K_M 1.1362× baseline; 14B Q5_K_M
    1.0345×; prefill 0.9947×; controls 0.9998–1.0006×; the identity check passes;
    formal A/B in §5.
- **[Record 218](cuda_optimization_steps/218-positions-cells-i32-memo.md)**
  re-measured the Qwen3-0.6B Q8_0/Q4_K_M prefill columns. Candidate `1349b3c` /
  binary `7ba63973…`, adding #1142's per-input positions/cells i32 memo on top
  of #1135's concat epilogue.
  - Formal: Qwen3-0.6B Q4_K_M gain bar 1.023× passed and 1.020× llama; Q8_0
    primary miss at 0.990× llama / 1.018× baseline; controls and identity
    passed; formal A/B in §5.
- **[Record 216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md)**
  supplied the prefill columns of Qwen2.5-0.5B Q4_K_M, Qwen2.5-7B Q4_K_M and
  Qwen2.5-14B Q4_K_M, and the remaining cells marked 216 in the source table.
  Candidate `0048c9f` / binary `1bd1216c…`. It includes the
  [#1100](https://github.com/yusiwen/minfer/issues/1100) decode fix,
  [#1107](https://github.com/yusiwen/minfer/issues/1107) decode shape gates,
  [#1108](https://github.com/yusiwen/minfer/issues/1108) small-id MMVQ shape
  table, [#1109](https://github.com/yusiwen/minfer/issues/1109) Qwen3
  mixed-quant QKV epilogue and
  [#1111](https://github.com/yusiwen/minfer/issues/1111) Q5_0 decode MMVQ path.
  - Formal: 5/5 bars; primary 0.987× llama; formal A/B in §4.2.

### Decode row history

These notes record how each current decode ratio was reached. They are
historical; the source table and window notes above give the latest record for
each current value.

- **Qwen2.5-0.5B Q4_K_M (1.099×):** after #1151, #1185, #1189, #1190, #1194 and
  #1200.
- **Qwen3-0.6B Q8_0 (1.048×):** up from 0.965× in record 214 and 0.990× in record
  218, after #1108/#1109/#1135/#1142/#1151/#1182/#1185/#1189 and #1200 — record
  239's window; refreshed in record 245 after #1228's fused split-attention
  launch (1.048× on the same-window llama 301.1).
- **Qwen3-0.6B Q4_K_M (1.134×):** up from 0.844× in record 214 after the #1108
  shape table, #1109 mixed-quant QKV epilogue, #1135 concat epilogue, #1142
  positions memo, #1151 Q4_K dense split-plane, #1185 attention-output fusion,
  #1189 residual-add fusion and #1200's host attention regime — record 239's
  window.
- **Qwen3-4B Q8_0 (1.039×):** covered by record 226.
- **Qwen3-4B Q4_K_M (1.161×):** refreshed in record 237 after
  #1109/#1135/#1142/#1151/#1185/#1189/#1190/#1200.
- **Qwen2.5-7B Q4_K_M (1.165×):** after #1151's Q4_K dense split-plane, #1185's
  fused attention-output pad40 quantize, #1189's fused residual add, #1190's
  FusedQKV preserve, #1194's unfused-FFN SwiGLU pad40 producer and #1200's host
  attention regime.
- **Qwen2.5-7B Q5_K_M (1.024×):** up from 0.951× after #1110's q5_K v1/v2 shape
  table.
- **Qwen2.5-7B Q4_0 (1.062×):** refreshed in record 237 after #1190, #1194 and
  #1200.
- **Qwen2.5-7B Q8_0 (1.007×):** level after record 237's window.
- **Qwen3-8B Q4_K_M (1.097×):** covered by record 226.
- **Qwen3-8B Q8_0 (1.013×):** refreshed in record 244 after #1225's Q8_0 concat
  p32 plane.
- **Qwen2.5-14B Q4_K_M (1.089×):** refreshed in record 237 after #1151, #1185,
  #1189, #1190, #1194 and #1200.

### Earlier windows and related records

The earlier pp3314 protocol measured 7B Q4_K_M at ~3,581 tok/s / 1.080× (the
8.1×-from-441-tok/s r-series campaign;
[CUDA_OPTIMIZATION.md](CUDA_OPTIMIZATION.md) §1.1). Long-context decode from
that campaign (7B @1.6K 1.052×, 14B @3.3K 0.950×) is in
[record 76](cuda_optimization_steps/76-d4-4-dpl-q6k-final.md) and was not
re-measured here.

The previous Qwen3 window is
[record 217](cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md). The
#1108 baseline measurements are
[record 215](cuda_optimization_steps/215-small-id-mmvq-shape-table.md), and the
prior eight-row windows are
[record 214](cuda_optimization_steps/214-q5-0-decode-mmvq.md) and
[record 209](cuda_optimization_steps/209-decode-mmvq-shape-gates.md), then
[record 204](cuda_optimization_steps/204-qwen3-readme-performance.md), the
six-row window
[record 203](cuda_optimization_steps/203-readme-performance-refresh.md).

- **Record 209** had three ratio misses and a formal 0.6B pp2048 miss whose
  recheck did not reproduce.
- **Record 214** passed 5/5 bars; its primary was 0.992× llama.
- **Record 217** missed the Qwen3-0.6B Q8_0 primary: 0.972× llama / 1.020×
  baseline. Its Q4_K_M gain bar at 1.012× passed; controls and identity passed;
  formal A/B in §4.2.
- **Record 215** holds the #1108 baseline measurements.
- **Record 204** was the previous window; **record 203** is the six-row window.
- The 7B Q8_0 `Weights+planes` cell reflects the #1116 consumer-aware plane fix
  ([record 206](cuda_optimization_steps/206-q80-plane-consumer.md)); its decode
  throughput is from the record-237 window.

### Tolerance classes

A tolerance class is a named allowance for a result that cannot be bitwise. The
rows and changes below use one.

- **q8-activation and attention-reduction rows.** The affected decode rows are
  Qwen3-0.6B Q8_0/Q4_K_M, Qwen2.5-0.5B Q4_K_M, Qwen2.5-7B Q5_K_M, and the
  affected control Qwen2.5-7B Q4_K_M, whose Q6_K attn_v moved and which flips
  at token 85. These rows exercise the
  [#1107](https://github.com/yusiwen/minfer/issues/1107) gates and, for the
  0.5B Q4_K_M row, the
  [#1111](https://github.com/yusiwen/minfer/issues/1111) Q5_0 decode MMVQ path
  and [#851](https://github.com/yusiwen/minfer/issues/851)'s hd-64 four-cell f16
  attention body. That body is an accumulation-order tolerance class: f16
  partial+combine 21.06 → 14.40 µs/layer and 40-step max|Δlogit| 0.4898 versus
  the baseline body, with identical greedy output
  ([record 221](cuda_optimization_steps/221-hd64-elem-4cell-attention.md)). All
  of these are q8-activation or attention-reduction tolerance classes: greedy
  output may differ from the f32 arm on near-ties, and no bitwise claim is made
  for those rows.
- **Rows with no new class.** The #1108 shape table, #1109 mixed-QKV epilogue
  and #1135 concat epilogue, #1142 positions/cells memo, #1151 Q4_K decode dense
  split-plane, #1182 `rms_norm_quant_pad40` one-pass fusion, #1185
  attention-output pad40 fusion, #1189 residual-add + rms fusion, #1190's
  `Op::FusedQKV` preserve, #1194's unfused-FFN SwiGLU pad40 producer, #1200's
  host attention regime and #1225's Q8_0 concat p32 plane are bitwise by
  construction (their parity gates assert it) and add no new tolerance class.
- **Qwen3-4B/8B rows.** The Q4_K_M rows run the #1109 mixed-quant epilogue on
  their 18 mixed layers (q8-activation class, same as Qwen3-0.6B Q4_K_M; no
  bitwise claim vs f32) and the #1135 concat epilogue on their 18 homogeneous
  layers. The Q8_0 rows run the concat epilogue on all 36 layers, and the 4B/8B
  Q8_0 rows also run the concat p32 plane (#1225), bitwise by the raw-vs-p32
  parity gate.
- **Qwen2.5-7B Q5_K_M.** This row adds
  [#1110](https://github.com/yusiwen/minfer/issues/1110)'s q5_K v1/v2
  **accumulation-order** class on top (same q8 activations and integer dp4a;
  kernel-level 1.3–2.1e-7 relative, not bitwise): its `id = 3584` q5_K tensors
  now run the v1 sub-block kernel while the homogeneous-layer `ffn_down` shape
  (`id = 18944`) stays v2. A 128-token greedy 7B Q5_K_M run is token-identical
  to the v2 baseline (max|Δlogit| 0.550). The same switch on Qwen3-0.6B Q5_K_M
  (secondary target, not in this table) flips one near-tie at position 160 of a
  128-token greedy run
  ([record 219](cuda_optimization_steps/219-q5k-decode-shape-table.md) §4.4).
- **The 0.5B `q4_k_m` file** is actually a Q5_0/Q8_0/Q6_K/Q4_K mixture
  ([record 214](cuda_optimization_steps/214-q5-0-decode-mmvq.md) §1; only
  `ffn_down` is a K-quant), not a plain Q4_K file.

### Decode path

**Kernel families.** Decode uses the dp4a MMVQ family for q4_K/q5_K/q6_K and
q4_0/q5_0/q8_0, plus split-KV attention and fused-QKV kernels. Q5_0 uses the
raw-22B kernel and the r8 one-warp-per-row geometry (#1111). q8_0 uses p32
split planes where registered (`id >= 2048`), including fused QKV/FFN concat
copies when they own the `nt == 1` matmul (#1225); smaller id shapes use the raw
doc-103 MMVQ path admitted by #1107. `MINFER_NO_Q80_P32=1` turns the p32 planes
off.

**Shape floors.** At `nt == 1`, the MMVQ floors are per type: Q8_0 `id ≥ 256`,
Q5_0 `id ≥ 256` with the r8 one-warp-per-row geometry at `id ≤ 1024` (#1111),
Q5_K/Q6_K `od·id ≥ 100k`, and Q4_K is resolved per device tier (GB10 256; other
tiers keep 2048). `nt 2–8` keeps its own floors. The #1108 shape table adds
Q4_K's half-warp row-per-warp kernel at `id ≤ 1024 && od ≥ 2048` and
64/128-thread Q6_K dense-split-plane launches at `id ≤ 1024`/`3072`
(`MINFER_NO_SMALL_ID_MMVQ=1` opt-out); both are bitwise-equal to the one-row
baseline. The #1110 q5_K table selects v1 for partial tails and full super-blocks
`id ≤ 8192` (all 7B `id = 3584` shapes and every Qwen3 Q5_K_M shape), and v2
above (the 7B homogeneous-layer `ffn_down` `id = 18944` stays v2).
`MINFER_MMVQ_V1=1` still forces v1 where `mmvq_v2` applies. See records
[209](cuda_optimization_steps/209-decode-mmvq-shape-gates.md),
[214](cuda_optimization_steps/214-q5-0-decode-mmvq.md),
[215](cuda_optimization_steps/215-small-id-mmvq-shape-table.md),
[216](cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) and
[219](cuda_optimization_steps/219-q5k-decode-shape-table.md).

**#1109 — fused QKV epilogue.** This folds Qwen3's 14 mixed-quant QKV layers
(q4_K q/k + q6_K v) into one `attn_norm_rope_store_f32` epilogue per layer:
per-head Q/K norm, no-bias RoPE and K/V store, 9 → 4 QKV-spine launches/layer,
full decode launch count 633 → 549 launches/token, bit-identical to the unfused
chain.

**#1135 — concat epilogue.** The homogeneous concat arm folds the same tail into
that epilogue for f32/f16 KV and preserves the pre-norm `MmqCache` plane (concat
layers 5 → 2 launches; Qwen3-0.6B decode launch count Q8_0 563 → 479, Q4_K_M
549 → 507 launches/token), while its packed q8_0 KV arm keeps the two-norm +
packed-store chain.

**#1142 — positions/cells memo.** Each I32 input's f32-bits→int32 conversion is
memoized per execution window (per-input scratch; 84 → 4 launches/token;
Qwen3-0.6B decode launch count Q8_0 479 → 399 and Q4_K_M 507 → 427
launches/token), bitwise.

**#1151 — Q4_K dense split plane.** Q4_K decode weights with `id % 256 == 0`
read a dense split-plane sibling (`[qs][sc]` per row, 32-byte aligned; one
`LDG.E.ENL2.256` + one `uint4` header load per 64-element pair; half-warp
`r8_dpl` at `id ≤ 1024`, one-row `v2_dpl` above). This is bitwise against the raw
kernels and built on the measured GB10 tier only. `MINFER_Q4K_DPL=0` drops it;
the plane is in `Weights+planes`.

**#1182 and #1185 — RMSNorm and attention-output quantization.** Since #1182,
the decode `rms_norm_quant_pad40` epilogue writes `y` and quantizes its pad40
plane in one pass at a hidden-size block width. This is bitwise; Qwen3-0.6B Q8_0
keeps 57 launches/token, and the family is 154.6 → 106.9 µs/token. Since #1185,
`gqa_attn_split_combine` also writes the attention-output pad40 plane when the
following `attn_output` MatMul is a pad40 decode-MMVQ consumer with
`hd % 32 == 0`. This is bitwise; Qwen3-0.6B Q8_0 decode goes from 13,566 to
12,614 launches per 34 forwards (28 fewer launches/token), and combine +
quantize from 98.4 to 69.2 µs/token. `MINFER_NO_DECODE_A_FUSE=1` keeps the
unfused chain.

**Switches and weight planes.** `MINFER_MMQ=0` restores the legacy f16 path;
`MINFER_NO_Q40_MMVQ=1` / `MINFER_NO_Q50_MMVQ=1` / `MINFER_NO_Q80_MMVQ=1` revert
the legacy-quant decode paths.

Optional weight planes are pre-expansion or scale copies of weights with a raw
fallback and a memory-budget gate. Per-class sizes and opt-outs are in
[MEMORY-POLICY-DESIGN.md §1.1](MEMORY-POLICY-DESIGN.md);
`MINFER_MMQ_Q6K_EXP=0` drops the q6_K `W_exp`/`W_dsc` planes,
`MINFER_MMQ_Q4K_DSC=0` drops the q4_K `W_dsc` plane, and `MINFER_Q4K_DPL=0` drops
the GB10-only q4_K decode dense split-plane. Q8_0's `Weights+planes` totals
(24.87 GiB for 7B after #1116, 1.86 GiB for Qwen3-0.6B) are mostly their p32 +
pad48 planes; the 7B total excludes the embedding-only `token_embd` planes that
#1116 no longer builds.

**Speculative decoding (not in this refresh).** With a 0.5B draft and adaptive
depth (campaign records
[94](cuda_optimization_steps/94-greedy-identity-and-d8-crossing.md),
[101](cuda_optimization_steps/101-steady-state-method.md) and
[104](cuda_optimization_steps/104-q80-p32-split-plane.md)), it measured
35.9/44.8 tok/s on 14B (prose/code) and 79.0 tok/s on 7B Q8_0.

**Device tiers.** Dispatch gates resolve from a device-tier table keyed by
compute capability (cc). `MINFER_DEVICE_TIER=<key>` forces a row for soak
testing; docs 105–106.

Decode analysis, principles and open fronts:
[CUDA-DECODE-CAMPAIGN.md](CUDA-DECODE-CAMPAIGN.md).

## Metal — Apple M4 Pro (2026-08-21, compute-graph path)

| Model | Prefill (pp499) | Decode (greedy) |
|-------|-----------------|-----------------|
| Qwen2.5-0.5B Q4_K_M | ~4460 tok/s | ~268 tok/s |
| Qwen2.5-0.5B Q4_0 | ~4775 tok/s | ~321 tok/s |
| Qwen2.5-1.5B Q4_K_M | ~1750 tok/s | ~153 tok/s |
| Qwen2.5-7B Q4_K_M | ~430 tok/s (pp31 ~250) | ~48 tok/s |

Metal prefill uses simdgroup matrix multiplications (GEMMs) for every quant type
(dispatched for `nt ≥ 2 && (od ≥ 2048 || nt ≥ 9)`); decode uses fused QKV/FFN
matmuls and a KV-parallel split attention. See
**[METAL_OPTIMIZATIONS.md](METAL_OPTIMIZATIONS.md)**.

## CPU (AVX2) reference

Qwen2-0.5B on i7-1260P: ~27 tok/s prefill / ~21 tok/s decode.

## Decode details across the GPU backends

Both GPU backends offload full layers with zero-copy buffers, fuse decode
QKV/FFN chains, use flash attention with online softmax, and keep an f16 KV
cache for 7B-class models.

CUDA adds CUDA Graph capture/replay (one graph launch per decode step) and
quantizes activations on the GPU (f32 → Q8_0). Metal reads f32 activations.
