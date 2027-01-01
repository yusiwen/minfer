# 199 · #1084 — pad40 attention-output tail fusion for non-256 widths (LANDED)

> **Result**: the causal FA prefill's `PAD40OUT` epilogue now owns the padded
> tail chunks of non-256 attention widths, so the K-quant/legacy attention-output
> `quantize_q8_0_pad40_t` prepass also fuses for Qwen2.5-0.5B (`n_head*hd = 896`,
> `nchunk = 28`, `nchunk_pad = 32`). Pure-legacy 0.5B models drop **48 → 0**
> launches over two passes; the mixed HF `Q4_K_M`/`Q5_K_M` files drop **72 → 24**
> (their 12 mixed `attn_v` layers keep a q/k prepass). Five alternating `pp2048`
> rounds: on **GB10** 0.5B Q4_0 **+1.59 %**, Q5_0 +1.57 %, f6 Q5_1 +1.64 %,
> Q4_K_M +1.82 %, Q5_K_M +1.45 %; on **A2000** Q4_0 **+1.27 %**, Q5_0 +1.22 %,
> f6 Q5_1 +1.44 %, Q4_K_M +1.28 %, Q5_K_M +1.21 %. All pre-registered bars pass
> with zero misses; whole-256 controls return to parity (A2000 0.998–1.001×,
> GB10 0.999–1.008×), greedy identities are identical, and the whole-256
> `PAD40OUT` SASS is byte-identical to #1081 after tail code is isolated in a
> `PAD40TAIL` template.
>
> **Bar**: registered in issue [#1084](https://github.com/yusiwen/minfer/issues/1084)
> (created 2026-12-20) before the candidate runs: 0.5B Q4_0 candidate/baseline
> `>= 1.010` on both boxes, Q5_0/Q5_1 and whole-256 controls `>= 0.995`. **MET**:
> Q4_0 1.0127× (A2000) and 1.0159× (GB10); all ten cells per box pass and
> `bar_misses = 0` in both `bench_matrix` summaries.
>
> **Commit**: `d696f6b` (tail isolation; implementation `4925a40`).
> **Date**: 2026-12-21. **Boxes**: `nuc11btmi7` (RTX A2000 12 GB, CUDA 12.8.93)
> and `dgxspark` (DGX Spark GB10, CUDA 13.0). **Fixtures**:
> `scripts/bench_cells/1084-a2000.toml`, `1084-gb10.toml`.
>
> **Update 2026-12-21 (#1087, record [200](./200-mixed-attn-norm-producer-fusion.md))**:
> the mixed HF residual is now fused too. A strict mode-1 legacy+Q8_0 producer
> window removes the 24 q/k `quantize_q8_0_pad40_t` launches over two passes
> (**24 → 0**) and `rms_norm_f32` 24 → 0 (`rms_norm_quant_f32_t` 70 → 94,
> total launches 1212 → 1188 / 1210 → 1186), while the Q8_0 v panel path is
> unchanged. Wall gain is only 0–0.35 % and the ≥1.010 mixed-cell bar was
> missed on A2000 (accepted with attribution); the 72 → 24 measurement above
> stays the historical record.

## 1. Background — where things stood

[#1081](https://github.com/yusiwen/minfer/issues/1081) (record
[198](./198-pad40-attn-output-fusion.md)) fused the K-quant/legacy
attention-output `pad40_t` prepass into the causal flash-attention (FA) prefill
for attention widths that are whole 256-k rows (`(n_head * hd) % 256 == 0`). On
the 0.6B cells this removed all 56 standalone `quantize_q8_0_pad40_t` launches
over two passes (A2000 +2.54–2.82 %, GB10 +2.15–4.16 %). The 7B cells stayed at
parity.

Qwen2.5-0.5B has `n_head = 14`, `n_head_kv = 2`, `hd = 64`, hidden 896, 24
layers. Its attention output is 896 wide: 28 quantize chunks, padded by the
raw-NB consumer to `nchunk_pad = 32` (four 8-chunk KDR k-tiles). The fused
epilogue was head-major: each head wrote its own `[h*CH, (h+1)*CH)` chunks.
Chunks `[28, 32)` therefore had no owner and were never written, while the
standalone prepass zero-filled them. The launcher, host wrapper, backend map and
consumer predicate also all required whole 256 rows. #1084 was the hand-off for
that residual and for the remaining non-q8_0 attention-output prepass on the 0.5B
cells.

#1074 (record [195](./195-05b-tail-p3-fusion-staging.md)) had already made the
RMSNorm/SwiGLU producers write the padded `nchunk_pad` plane for whole-32-block
tails (mode 1 only; mode 2 stayed whole-256) and added the `TAIL8` staging
specialization. Its A2000 attribution left the 24-per-pass attention-output
prepass as the last `pad40_t` producer for the 0.5B cells. The 0.5B model files
come in two shapes: Hugging Face (HF) `q4_0` is pure Q4_0 (all 896/4864-wide
blocks); HF `q4_k_m` and `q5_k_m` carry q5_0/q5_1 on the 896-wide projections,
but they have **12 `attn_v` layers in Q8_0**, so those layers keep a mixed q/k/v
prepass.

## 2. Principle — owning the padded tail without slowing the 256 path

The pad40_t plane is indexed `[ntb][nchunk_pad]` with two per-block regions:
`MMQ_A_QASZ = 2048 B` of swizzled qs and `MMQ_A_SDASZ = 256 B` of packed
`d|ssum`. Each 64-token block therefore has `nchunk_pad - nchunk` **contiguous**
tail chunks at the end of its chunk range. In the standalone plane every byte in
those chunks is zero, and the swizzle is a permutation. Zeroing the contiguous
2048 B / 256 B regions with `uint4` stores is therefore byte-identical to the
standalone kernel's per-token swizzled zero stores, so the tail needs no second
copy of the swizzle formula.

Ownership must be exclusive and clipped. A tile owns `tb = tq0/64` and, if
present, `tb+1`. Tail chunk `j` belongs to head `j % nh`, so 896's four tail
chunks are spread across heads 0–3 instead of all landing on head 0. A
head-0-only zero-fill is correct, but it leaves one CTA with 4 extra chunks per
row. The number of allocated blocks is `ntb = ceil(nt/64)`, so a partial last
tile must clip with `tb < ntb`: `nt = 20` has only `tb = 0`, and `nt = 130` has
only `tb = 2` in its second tile. An unconditional "both blocks of the tile"
writes past the allocation.

The second principle is **codegen isolation**. `fa_prefill_kv` is register
sensitive: one block per streaming multiprocessor (SM) at hd 128 with 122–128
registers. Adding a runtime tail branch to the shared `PAD40OUT` template
changed the whole-256 kernels' SASS and cost 0.4–0.7 % on the 0.6B controls. The
tail path is therefore a separate template instantiation (`PAD40TAIL = true`),
selected by the launcher only when `(n_head*hd) % 256 != 0`. The eight whole-256
instances keep the #1081 epilogue body verbatim and compile to byte-identical
SASS.

## 3. Implementation

### 3.1 Design choices

- **Kernel**: `fa_prefill_kv` gains a trailing `PAD40TAIL = false`. The eight
  whole-256 `PAD40OUT` instances (hd 64/128 × f16/q8_0 × mode 1/skip) emit no
  tail code. Four mode-1 tail instances (hd 64/128 × f16/q8_0) carry the
  zero-fill; they are prewarmed and hd-128 opt-in'd. The mode-1 launcher selects
  the tail template when `(nh*hd) % 256 != 0`. The skip launcher keeps its
  whole-256 gate.
- **Host**: `gqa_attn_kv_prefill_pad40` accepts `dim % 32 == 0` and requires
  `nh > 0`, `nk > 0`, `nh % nk == 0`. It forces `skip_f32 = skip_f32 &&
  dim % 256 == 0`, so a tail width can never request the skip kernel. Both
  launchers also validate `nh % nk == 0`, because the kernel's `hk = h/(nh/nk)`
  would otherwise read past the key-value (KV) head range.
- **Graph**: `fused_a_pad40` is the mode-1 eligible set: the existing
  whole-256 strict direct/contiguous window **union** a legacy-only tail window
  (CUDA, non-transposed Q4_0/Q4_1/Q5_0/Q5_1 MatMuls, `in_dim == n_head*hd`,
  registered weight, raw-NB gates on, producer not a graph output). The new
  `fused_a_pad40_skip` holds only the whole-256 strict window.
  `pad40_producer_mode()` mirrors `kquant_producer_mode()`: a global mode-2
  request outside the skip set degrades to mode 1. `kquant_skip_consumer_ready`
  and the weight-registration gates are unchanged.
- **Legacy predicate**: `legacy_raw_group_ready` keeps its loose
  `matmul_consumers` traversal for RMSNorm/SwiGLU and shares only the
  per-consumer predicate with the new strict `legacy_tail_window_ready`.
- **Q5_0/Q5_1 models**: official HF Q5_0 is pure Q5_0 (all 896/4864 blocks) and
  is the Q5_0 acceptance cell. The Q5_1 acceptance cell uses the F6 pure Q5_1
  reference (`~/.cache/minfer/f6-src/ref/qwen2.5-0.5b-q5_1.gguf`, tied
  embedding, no `output.weight`, `general.name = "Hf Src"`). That file is
  structurally different from an official HF Q5_1 release; its throughput is
  reported as a pure-legacy geometry check, not as an official-model result. The
  HF `q4_k_m`/`q5_k_m` files are diagnostic cells: their 896-wide weights are
  q5_0/q5_1 with 12 Q8_0 `attn_v` layers.
- **No new env default, quantization format, or weight plane.** The standalone
  prepass still runs for non-eligible windows and for the mixed q/k+v groups.

### 3.2 Key code

The tail zero-fill inside the mode-1 tail instantiation
([attention_prefill.cu](../../src/cuda/kernels/attention_prefill.cu#L659-L690)):

```cuda
if constexpr (PAD40TAIL) {
    const int ntb = t_limit >> 6;
    const int tail = nchunk_pad - nchunk;
    if (tail > 0 && h < tail) {
        const int my_tail = (tail - 1 - h) / nh + 1;
        const int tb0 = tq0 >> 6;
        const int ntb_tile = min(2, ntb - tb0);
        for (int tbi = 0; tbi < ntb_tile; ++tbi) {
            const int tb = tb0 + tbi;
            for (int ti = 0; ti < my_tail; ++ti) {
                const int b = nchunk + h + ti * nh;
                const size_t qoff = ((size_t)tb * nchunk_pad + b) * MMQ_A_QASZ;
                const size_t soff = ((size_t)tb * nchunk_pad + b) * MMQ_A_SDASZ;
                for (int w = tid; w < MMQ_A_QASZ / 16; w += FA_NT)
                    *reinterpret_cast<uint4*>(yq + qoff + (size_t)w * 16) =
                        make_uint4(0, 0, 0, 0);
                for (int w = tid; w < MMQ_A_SDASZ / 16; w += FA_NT)
                    *reinterpret_cast<uint4*>(ysda + soff + (size_t)w * 16) =
                        make_uint4(0, 0, 0, 0);
            }
        }
    }
}
```

Launcher selection ([attention_prefill.cu](../../src/cuda/kernels/attention_prefill.cu#L1163-L1206)):
`const bool tail = (long long)nh * hd % 256 != 0;`. The tail branch launches the
four `PAD40TAIL=true` instantiations; the existing whole-256 branch and its
launch-site names are unchanged. The skip launcher still rejects
`(nh*hd) % 256 != 0`.

Graph eligibility and mode
([cuda_backend.rs](../../src/graph/cuda_backend.rs#L333-L376),
[L507-L525](../../src/graph/cuda_backend.rs#L507-L525),
[L724-L736](../../src/graph/cuda_backend.rs#L724-L736)):

```rust
// mode-1 tail window: strict direct/contiguous, legacy only, exact width
fn legacy_tail_window_ready(&self, graph, id, dim) -> bool {
    if !Self::legacy_raw_gates_on() { return false; }
    let Some(consumers) = graph.direct_matmul_consumer_window(id) else { return false; };
    consumers.iter().all(|&cid| {
        let NodeMeta::MatMul(m) = &graph.node(cid).meta else { return false; };
        m.in_dim == dim && self.legacy_raw_consumer_ready(graph, cid)
    })
}
fn pad40_producer_mode(&self, node: usize) -> u8 {
    let requested = self.state.mmq_a_fuse_mode();
    if requested == 0 || !self.fused_a_pad40_ok(node) { return 0; }
    if requested == 2 && self.fused_a_pad40_skip_ok(node) { 2 } else { 1 }
}
```

The whole-256 path still maps through `kquant_skip_consumer_ready`. The skip set
is populated only from that branch, so tail nodes always take mode 1 even when
`NbBtGuard::mode2()` forces the global policy to 2.

### 3.3 Pitfalls

- **The first revision regressed whole-256 controls.** A runtime tail branch in
  the shared `PAD40OUT` epilogue changed the whole-256 codegen. A2000 0.6B Q4_0
  dropped 0.69 % (pad40-skip FA 62.67 → 71.53 ms over 56 launches, same kernel);
  A2000 Q5_K_M/Q5_1 dropped 0.45–0.55 %, and GB10 Q5_1 0.52 %. Moving the tail
  code into `PAD40TAIL=true` restored all eight whole-256 functions to identical
  register counts and byte-identical SASS (see §4). The final run has all
  controls at 0.998–1.008×.
- **`t_limit`, not `nt`, clips the block loop.** For `nt = 20`, `tb = 1` is not
  allocated. For `nt = 130`, the second tile only owns `tb = 2`. The kernel
  test fills a one-block guard after the plane and rejects writes past `ntb`.
- **`(nh*hd) % 32 == 0` is effectively always true for hd 64/128.** The real
  relaxation is admitting non-256 widths. The `hd ∈ {64,128}` check and the new
  `nh % nk == 0` check stay at the launcher.
- **Mixed HF Q4_K_M/Q5_K_M cannot reach zero.** Their 12 mixed `attn_v` layers
  keep a q/k prepass per pass; the expected count is 72 → 24, not 48 → 0. The
  issue text's "56 → 0" was the 0.6B (28-layer) count. The 0.5B baseline census
  is 48 for pure legacy and 72 for the mixed files.
- **Model provenance matters for Q5_1.** The F6 reference is pure Q5_1, but it
  is tied and not an official HF release. The 0.5B Q5_0 cell uses the official
  file (`sha256 925946ab…`). The HF Q4_K_M/Q5_K_M 896-wide projections were
  verified with a direct GGUF tensor-type parse (q5_0/q5_1 plus q8_0 `attn_v`).
- **`nsys` warmup count.** The nsys fixtures set
  `MINFER_BENCH_WARMUP_MS=0`, so each profile is exactly one warmup plus one
  measured pass. `q8_pad40` is a custom family because the built-in
  `quantize_q8_0_pad40` regex does not match the `_t` kernel.
- **Launch-site fixture.** The four tail instantiation sites are driven by the
  #162 gate, and the fixture grows 176 → 180 rows. Whole-256 site names are
  unchanged.

## 4. Verification

- **Kernel byte identity** — `pad40_attention_fused_kernel_matches_standalone`
  (GB10) covers 8 shapes × `nt ∈ {20,64,65,129,130,192,200,2048}`: the official
  896 hd-64 geometry (nh 14, nk 2), an hd-128 896 tail (nh 7, nk 1), T=2/4/6
  tails (including T > nh), whole-256/512 controls, 0x5A-filled planes plus a
  full padded-block guard, and byte equality of the whole plane against
  `quantize_q8_0_pad40_t`. The f32 output equals ordinary FA. The skip launcher
  returns −1 for every tail width, and the invalid grouped-query attention (GQA)
  `nh=7,nk=2` is refused.
- **Graph/cache** — six `pad40_attn` tests pass: the tail map matrix (Q4_0/
  Q4_1/Q5_0/Q5_1 true; Q4_K/Q5_K/Q6_K/Q8_0, mixed, CPU, interleaved,
  producer-output, `in_dim=512` mismatch, transposed-B, unregistered and
  direct-view false; skip accessor false for every tail), forced global mode 2
  on all four legacy consumers (`fused > 0`, `cuda_attn_pad40_skip == 0`, f32
  output written, MatMul/f32 identical to mode 0/1), packed q8_0 KV tail at
  `nt=130`, and the unchanged whole-256 mode-0/1/2, skip-failure fallback and
  packed-q8_0-skip tests. `kquant_skip` (6), `attention` (7) and `skip_f32` (4)
  tests also pass, proving the legacy predicate refactor kept RMSNorm/SwiGLU
  behavior.
- **SASS/codegen** — ptxas on sm_86 and sm_121 shows all 29 existing FA kernels
  keep their instruction streams, and the eight whole-256 `PAD40OUT` functions
  have the exact #1081 register counts and byte-identical SASS. The four new
  tail instances have zero spills (sm_86: F16 hd64 96 regs, F16 hd128 122, Q8_0
  hd64 76, Q8_0 hd128 122; sm_121: 80/122/79/123).
- **Mutation evidence** — four mutations, each run against the new gates on
  GB10:
  1. disabling the tail zero-fill (`if (false && tail > 0 ...)`) fails
     `pad40_attention_fused_kernel_matches_standalone` at the first tail byte:
     `0.5b-896-hd64: pad40 fused qs plane (nt 20): first difference at 57344:
     0x00 vs 0x5a` (57344 = chunk 28 × 2048);
  2. letting `pad40_producer_mode` return 2 for a tail node fails the tail map
     test at `q4_0: tail effective mode under forced mode-2 request`;
  3. weakening the tail consumer check from `in_dim == dim` to `in_dim % 32 ==
     0` fails at `dim_mismatch: tail pad40 mode-1 map`;
  4. removing the `t_limit`/`ntb` clip (`ntb_tile = 2` unconditionally) fails
     at `0.5b-896-hd64: fused qs guard (nt 20): first unexpected byte at 57344:
     0x00 (expected 0x5a)` — the extra block writes into the guard.
- **Suites** — GB10 full CUDA suite: engine lib **695 passed / 0 failed /
  22 ignored**, all targets **909 passed / 0 failed / 63 ignored**. A2000 full
  CUDA suite (run with `CUDA_VISIBLE_DEVICES=$A2000_UUID`; the host also has a
  2080 Ti): engine lib **697 passed / 0 failed / 23 ignored**, all targets
  **911 passed / 0 failed / 64 ignored**; `cuda_prefill_mmq_parity` green. The
  A2000 baseline before this change was 694/0/23 lib and 908/0/64 all targets,
  so the +3 tests are the three #1084 tests.
- **Greedy identity** — 155-token prompt, 20 greedy tokens, seed 42, arms
  baseline/candidate/mode1/unfused: Q4_0 `c2d974c5…`; Q5_0, f6 Q5_1, Q4_K_M,
  Q5_K_M all `581f1aff…` on both boxes (identical across all four arms).
- **Launch-site audit** — 180 `<<<` sites, all named/read; `sites.rs` drives the
  four tail instantiations; `bench_matrix --selftest` 0 failures.
- **Regression matrices** — A2000 5-cell 0.9991–1.0020× and GB10 11-cell
  0.9992–1.0108×, all bars pass and `bar_misses = 0`; details in §5.4.

## 5. Results

### 5.1 DGX Spark GB10 (5 strict alternating rounds, `pp2048`, f16 KV)

| cell | baseline | candidate | ratio | delta | bar |
|---|---:|---:|---:|---:|---|
| 0.5B Q4_0 | 31,575.0 | **32,077.8** | **1.0159×** | **+1.59 %** | ≥1.010 pass |
| 0.5B Q5_0 (official HF) | 29,892.9 | **30,363.6** | 1.0157× | +1.57 % | ≥0.995 pass |
| 0.5B Q5_1 (F6 pure ref) | 32,465.3 | **32,999.3** | 1.0164× | +1.64 % | ≥0.995 pass |
| 0.5B Q4_K_M (diagnostic) | 29,913.2 | **30,457.6** | 1.0182× | +1.82 % | ≥0.995 pass |
| 0.5B Q5_K_M (diagnostic) | 32,422.9 | **32,893.6** | 1.0145× | +1.45 % | ≥0.995 pass |
| 0.6B Q4_0 control | 28,075.0 | 28,273.0 | 1.0071× | +0.71 % | ≥0.995 pass |
| 0.6B Q5_1 control | 26,320.2 | 26,399.3 | 1.0030× | +0.30 % | ≥0.995 pass |
| 0.6B Q5_K_M control | 25,282.3 | 25,370.8 | 1.0035× | +0.35 % | ≥0.995 pass |
| 0.6B Q8_0 control | 26,787.4 | 27,005.7 | 1.0081× | +0.81 % | ≥0.995 pass |
| 7B Q4_0 control | 4,044.05 | 4,038.46 | 0.9986× | −0.14 % | ≥0.995 pass |

`bar_misses = 0`; `identity_failures = 0`; `nsys_expected_failures = 0`.

### 5.2 RTX A2000 12 GB (5 strict alternating rounds, `pp2048`, f16 KV)

| cell | baseline | candidate | ratio | delta | vs llama | bar |
|---|---:|---:|---:|---:|---:|---|
| 0.5B Q4_0 | 16,308.0 | **16,515.2** | **1.0127×** | **+1.27 %** | 0.9499× | ≥1.010 pass |
| 0.5B Q5_0 (official HF) | 15,177.4 | **15,363.3** | 1.0122× | +1.22 % | 0.9377× | ≥0.995 pass |
| 0.5B Q5_1 (F6 pure ref) | 14,679.6 | **14,891.5** | 1.0144× | +1.44 % | 0.9259× | ≥0.995 pass |
| 0.5B Q4_K_M (diagnostic) | 15,095.4 | **15,288.6** | 1.0128× | +1.28 % | 0.9498× | ≥0.995 pass |
| 0.5B Q5_K_M (diagnostic) | 14,755.3 | **14,933.4** | 1.0121× | +1.21 % | 0.9462× | ≥0.995 pass |
| 0.6B Q4_0 control | 12,935.4 | 12,944.4 | 1.0007× | +0.07 % | 1.0438× | ≥0.995 pass |
| 0.6B Q5_1 control | 11,773.0 | 11,786.8 | 1.0012× | +0.12 % | 0.9948× | ≥0.995 pass |
| 0.6B Q5_K_M control | 11,965.6 | 11,966.0 | 1.0000× | +0.00 % | 1.0187× | ≥0.995 pass |
| 0.6B Q8_0 control | 13,678.0 | 13,647.4 | 0.9978× | −0.22 % | 1.1060× | ≥0.995 pass |
| 7B Q4_0 control | 1,447.91 | 1,448.04 | 1.0001× | +0.01 % | 0.8814× | ≥0.995 pass |

`bar_misses = 0`; `identity_failures = 0`; `nsys_expected_failures = 0`.
llama build `ca3d5a3e1` seen. The 0.5B cells remain below llama (0.93–0.95×,
the accepted #1074 residual), but all improve over baseline.

### 5.3 `nsys` census (two passes = 1 warmup + 1 measured)

| box / cell | `q8_pad40_t` baseline → candidate | `fa_prefill_kv` baseline → candidate | kernel sum baseline → candidate |
|---|---|---|---|
| GB10 Q4_0 | 2.28 ms / 48 → **0 / 0** | 8.34 → 8.68 ms | 128.92 → 127.02 ms |
| GB10 Q5_0 | 2.22 ms / 48 → **0 / 0** | 8.15 → 8.92 ms | 136.11 → 134.16 ms |
| GB10 f6 Q5_1 | 2.30 ms / 48 → **0 / 0** | 8.30 → 8.71 ms | 124.86 → 123.69 ms |
| GB10 Q4_K_M | 3.62 ms / 72 → **1.20 / 24** | 8.28 → 8.72 ms | 137.28 → 133.27 ms |
| GB10 Q5_K_M | 3.46 ms / 72 → **1.25 / 24** | 8.33 → 8.72 ms | 126.87 → 124.29 ms |
| A2000 Q4_0 | 4.14 ms / 48 → **0 / 0** | 24.67 → 26.63 ms | 257.29 → 265.27 ms* |
| A2000 Q5_0 | 4.13 ms / 48 → **0 / 0** | 24.50 → 24.82 ms | 270.18 → 268.89 ms |
| A2000 f6 Q5_1 | 4.26 ms / 48 → **0 / 0** | 25.31 → 24.40 ms | 281.06 → 271.66 ms |
| A2000 Q4_K_M | 6.22 ms / 72 → **2.08 / 24** | 24.55 → 24.40 ms | 267.61 → 263.47 ms |
| A2000 Q5_K_M | 6.22 ms / 72 → **2.09 / 24** | 24.61 → 24.58 ms | 271.09 → 267.91 ms |

\* The A2000 sequential profile's kernel sum drifted upward on Q4_0 while its
five-round wall time improved; as in #1081, the wall measurement is
authoritative for A2000. The fused epilogue adds ~0.3–0.8 ms across 48 launches
on GB10 and ~0–2 ms on A2000; the removed prepass is 2.2–4.3 ms (pure legacy)
or 2.2–4.1 ms of the 6.2 ms mixed prepass.

Total launches drop by exactly 48 per box for the pure-legacy cells
(1,212→1,164 Q4_0; 1,210→1,162 Q5_0/f6 Q5_1) and by 48 for the mixed cells
(1,260→1,212 Q4_K_M; 1,258→1,210 Q5_K_M), with `fa_prefill_kv = 48` unchanged.

### 5.4 Regression matrices

- **A2000 5-cell** (`1074-regression-nuc11.toml`, bars ≥0.99, 5 alternating
  rounds): 0.6B Q4_0 1.0020×, Q5_0 0.9997×, Q5_1 1.0002×, Q5_K_M 0.9991×,
  7B Q4_0 1.0004× — all pass.
- **GB10 11-cell** (`1022-regression-gb10.toml`, bars ≥0.98): 0.6B Q8_0
  1.0108×, Q4_K_M 1.0041×, Q6_K 1.0009×, Q5_K_M 1.0035×, Q4_0 1.0054×, Q4_1
  1.0019×, Q5_0 1.0011×, Q5_1 1.0013×; 7B Q4_K_M 0.9992×, Q5_K_M 1.0090×,
  Q4_0 1.0013× — all pass; `bar_misses = 0` in both summaries.

## 6. Lessons

1. **A runtime tail branch in a register-sensitive kernel is a whole-256
   feature.** Isolate tail geometry in a template parameter, and prove codegen
   equality with ptxas/SASS before accepting controls.
2. **The standalone prepass is the specification for the plane.** Its all-zero
   tail chunks are contiguous per 64-token block, so zero-fill needs no second
   swizzle copy. Guard bytes after the plane catch both missing fill and
   `ntb`-clipping bugs.
3. **Global mode 2 is a request, not a per-node permission.** Pair the mode-1
   map with an explicit whole-256-only skip set and force `skip_f32=false` in
   the host wrapper and skip launcher. Tests should force mode 2 to prove tail
   degradation rather than relying on `nb_bt_only` being clear.
4. **Fix acceptance counts from the model's layer count, not the previous
   model's.** 0.6B's 56 is 28 layers × 2 passes; 0.5B's pure-legacy baseline is
   48 and the mixed HF files keep 24 launches for their mixed q/k groups.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
