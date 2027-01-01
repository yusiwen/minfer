# 198 · #1081 — K-quant/legacy attention-output pad40_t fusion into the FA prefill

> **Result**: the attention-output `quantize_q8_0_pad40_t` prepass is now fused
> into the causal FA prefill epilogue for K-quant/legacy consumers, on the same
> strict direct/contiguous window and `MmqCache` contract as the q8_0 `Q8OUT`
> fusion. The standalone prepass drops **56 → 0 launches** over two passes, and
> every non-q8_0 cell gains with no control regression: on **A2000** Q5_K_M
> **+2.69 %**, Q5_1 **+2.82 %**, Q5_0 **+2.54 %**, Q4_0 **+2.67 %**, Q4_1
> **+2.79 %**, Q8_0 +0.08 %; on **GB10** Q5_K_M **+3.46 %**, Q4_0 **+4.05 %**,
> Q5_1 +2.15 %, Q5_0 +3.32 %, Q4_1 +3.57 %, Q4_K_M +3.98 %, Q6_K +4.16 %,
> Q8_0 +0.43 %. All pre-registered bars pass, the greedy identities are
> identical across baseline/candidate/mode 1/unfused, and the new kernel test
> proves the fused `pad40_t` plane byte-identical to the standalone kernel for
> hd 64/128 and nt 20/64/65/130/200. A2000 Q5_1 reaches **0.9963× llama**
> (from 0.9690×); Q5_K_M reaches **1.0195×**.
>
> **Update 2026-12-21 (#1084, record [199](./199-pad40-attn-output-tail-fusion.md))**:
> non-256 attention widths (0.5B 896) now fuse too. A separate `PAD40TAIL`
> template zero-fills the padded tail chunks so the whole-256 `PAD40OUT` SASS
> stays byte-identical to this record; pure-legacy 0.5B
> `quantize_q8_0_pad40_t` drops **48 → 0** over two passes (mixed HF
> Q4_K_M/Q5_K_M keep **72 → 24** from their mixed q/k groups). GB10 0.5B Q4_0
> +1.59 %, A2000 Q4_0 +1.27 %, whole-256 controls 0.998–1.008×. The 56 → 0
> and 0.6B measurements above stay the historical record.
>
> **Update 2026-12-21 (#1087, record [200](./200-mixed-attn-norm-producer-fusion.md))**:
> the mixed HF Q4_K_M/Q5_K_M q/k residual is fused too: the 24
> `quantize_q8_0_pad40_t` launches over two passes drop to 0 and
> `rms_norm_f32` 24 → 0, but the wall gain is only 0–0.35 % and the ≥1.010
> mixed-cell bar was missed on A2000 (accepted with attribution). The 72 → 24
> measurement above stays the historical record.

## 1. Fixture, baselines and pre-registered bars

Fixtures: [`scripts/bench_cells/1081-a2000.toml`](../../scripts/bench_cells/1081-a2000.toml)
and [`scripts/bench_cells/1081-gb10.toml`](../../scripts/bench_cells/1081-gb10.toml).
Baseline is the current master before #1081 (code identical to #1072):
A2000 `minfer-1072-final` (`8bd261b6…`), GB10 `249d9f02…`; candidates:
A2000 `e6dbcd9d…`, GB10 `36768181…`. Five strict alternating `pp2048` rounds.

Pre-registered before the candidate runs (#1081 wording):

- A2000: Q5_1 `candidate/baseline >= 1.015` (≥1.5 %); Q5_K_M/Q5_0/Q4_0/Q4_1/Q8_0
  `>= 0.995` (no regression);
- GB10: Q5_K_M and Q4_0 `candidate/baseline >= 1.015` (≥1.5 %);
  Q5_1/Q5_0/Q4_1/Q8_0/Q4_K_M/Q6_K `>= 0.995` (no regression).

## 2. Change

- [`src/cuda/kernels/attention_prefill.cu`](../../src/cuda/kernels/attention_prefill.cu):
  `fa_prefill_kv` gains a trailing `PAD40OUT` template parameter (default
  false; existing Q8OUT/ordinary instantiations are unchanged). With
  `PAD40OUT=true`, the existing `Q8OUT` f32 output stage is quantized into the
  pad40_t layout instead of the q8_0 panel image. Each block owns its head's
  `CH = HD/32` chunks for its 128-token tile and writes the two 64-token
  `MMQ_A_QASZ=2048` qs blocks and `MMQ_A_SDASZ=256` packed `d|ssum` blocks with
  the standalone kernel's swizzle, zero-filling rows `[nt, ntb*64)` and
  skipping rows past `ntb*64`; `SKIP_F32` compiles out the f32 output stores.
  Eight new instantiations (hd 64/128 × f16/q8_0 × mode1/skip) are prewarmed
  and hd-128 opt-in'd. The launcher gates `(nh*hd) % 256 == 0`, and non-256
  widths keep the standalone prepass (hand-off #1084).
- [`src/cuda/methods/attention.rs`](../../src/cuda/methods/attention.rs):
  `gqa_attn_kv_prefill_pad40` allocates the `buf_qa8_t`/`buf_sda_t` plane
  (`ntb = ceil(nt/64)`, `nchunk_pad = round8(nh*hd/32)`) and records it in
  `MmqCache` under `(o, nt, nh*hd)`. Mode 2 records `dead_write=true`, while
  mode 1 records false. Existing `gqa_attn_kv_prefill_once` now dispatches an
  `AttnOut::{Q8,Pad40}` enum; its fallback ladder is skip → mode 1 → ordinary.
- [`src/graph/cuda_backend.rs`](../../src/graph/cuda_backend.rs):
  `fused_a_pad40` is built for `Op::Attn` producers that are not graph outputs
  and whose `direct_matmul_consumer_window` is entirely CUDA non-transposed
  raw-NB Q4_K/Q5_K/Q6_K/legacy MatMuls with `in_dim == n_head*hd` and
  registered weights. The attention arm fuses only when `nt>16`, the call is
  causal, `hd in {64,128}`, MMQ A-fuse is enabled and `mmq_raw_kd == 8`. Mode 2
  (`mmq_a_fuse_mode()==2`) selects the skip kernel; everything else keeps mode 1.
- [`src/cuda/methods/mmq_quant.rs`](../../src/cuda/methods/mmq_quant.rs):
  `record_mmq_cache_transposed` becomes `pub(super)` for the attention host
  wrapper.
- Tests: [`src/graph/cuda_backend/tests/pad40_attn.rs`](../../src/graph/cuda_backend/tests/pad40_attn.rs)
  (map strictness; Q5_K/Q4_K/Q4_0 mode 0/1/2 + fallback + packed-q8_0 staged
  key-value (KV) cache), `src/cuda/methods/tests.rs` (full-plane byte identity,
  non-256 refusal), `src/cuda/issue162_tests/sites.rs` + the 176-row launch
  fixture.

## 3. A2000 results (RTX A2000 12 GB, 0.6B, pp2048, 5 rounds)

| cell | llama | baseline | candidate | Δ vs baseline | candidate/llama |
|---|---:|---:|---:|---:|---:|
| Q5_K_M | 12,049.2 | 11,962.3 | **12,283.8** | **+2.69 %** | 1.0195× |
| Q5_1 | 11,961.0 | 11,589.7 | **11,916.2** | **+2.82 %** | 0.9963× |
| Q5_0 | 12,052.8 | 12,058.3 | 12,364.0 | +2.54 % | 1.0258× |
| Q4_0 | 12,330.9 | 12,535.3 | 12,869.7 | +2.67 % | 1.0437× |
| Q4_1 | 12,010.4 | 12,313.6 | 12,657.3 | +2.79 % | 1.0539× |
| Q8_0 (control) | 12,271.2 | 13,569.6 | 13,580.1 | +0.08 % | 1.1067× |

All ranges are separated except the Q8_0 control, which is flat as expected: its
attention output already takes the q8_0 `Q8OUT` epilogue. Bars: Q5_1 1.0282×
passes the >=1.015 bar; all controls pass >=0.995.

## 4. GB10 results (DGX Spark, 0.6B, pp2048, 5 rounds)

| cell | baseline | candidate | Δ vs baseline |
|---|---:|---:|---:|
| Q5_K_M | 24,269.4 | **25,108.8** | **+3.46 %** |
| Q4_0 | 27,016.4 | **28,111.6** | **+4.05 %** |
| Q5_1 | 25,360.8 | 25,905.2 | +2.15 % |
| Q5_0 | 25,900.8 | 26,761.8 | +3.32 % |
| Q4_1 | 26,642.5 | 27,593.4 | +3.57 % |
| Q4_K_M | 26,886.2 | 27,955.2 | +3.98 % |
| Q6_K | 25,537.2 | 26,599.6 | +4.16 % |
| Q8_0 (control) | 26,482.8 | 26,595.7 | +0.43 % |

All bars pass (Q5_K_M 1.0346× and Q4_0 1.0405× >=1.015; controls >=0.995).

## 5. `nsys` census (two passes)

| profile | launches | `quantize_q8_0_pad40_t` | FA kernel | total kernel |
|---|---:|---:|---:|---:|
| A2000 Q5_K_M baseline | 1,354 | 9.68 ms / 56 | 64.73 ms | 345.12 ms |
| A2000 Q5_K_M candidate | **1,298** | **0** | 69.58 ms | 350.25 ms |
| A2000 Q4_0 baseline | 1,356 | 10.11 ms / 56 | 67.67 ms | 337.24 ms |
| A2000 Q4_0 candidate | **1,300** | **0** | 65.78 ms | 319.80 ms |
| GB10 Q5_K_M baseline | 1,354 | 5.31 ms / 56 | 21.77 ms | 166.78 ms |
| GB10 Q5_K_M candidate | **1,298** | **0** | 21.59 ms | 159.60 ms |
| GB10 Q4_0 baseline | 1,356 | 5.48 ms / 56 | 21.64 ms | 148.62 ms |
| GB10 Q4_0 candidate | **1,300** | **0** | 22.20 ms | 142.49 ms |

The fused epilogue adds ~0–5 ms across 56 attention launches (the f32 skip
recovers part of it on Q4_0) while removing the 5.3–10.1 ms prepass; the
same-session wall numbers above are authoritative. A2000 Q5_K_M's sequential
profile shows raw and flash-attention (FA) drift that raises the kernel sum,
while its five-round wall result is +2.69 % with separated ranges; GB10's kernel
sum falls on all cells. Q5_1/Q5_0 candidate profiles also read 1,298 launches and
0 prepass launches.

## 6. Validation

- **Greedy identity (134-token prompt, 20 tokens), baseline == candidate ==
  mode 1 == unfused**: A2000 Q5_K_M `7083802f…`, Q5_1 `9305fb91…`, Q5_0
  `fd9493d9…`, Q4_0 `6124dbcb…`; GB10 Q5_K_M/Q5_1/Q4_0 the same.
- **Kernel byte identity**: `pad40_attention_fused_kernel_matches_standalone`
  compares the whole padded plane against `quantize_q8_0_pad40_t` for
  hd 64/128, nt 20/64/65/130/200, mode 1 and skip; also asserts the launcher
  refuses a non-256 width.
- **Graph/cache**: Q5_K/Q4_K/Q4_0 attention+MatMul arms mode 0/1/2 bit-identical,
  mode 2 leaves the f32 output sentinel untouched (proving the consumer hit the
  `dead_write` cache entry), injected skip-launch failure falls back to mode 1
  with f32 written, and the packed-q8_0 staged KV route matches unfused.
- **A2000**: full CUDA suite engine lib **694 passed / 0 failed / 23 ignored**,
  all targets **908 / 0 / 64**, `cuda_prefill_mmq_parity` green.
- **GB10**: full CUDA suite engine lib **692 passed / 0 failed / 22 ignored**,
  all targets **906 / 0 / 63**, `cuda_prefill_mmq_parity` green.
- **Regression**: GB10 11-cell matrix all pass (all ≥0.98): 0.6B Q8_0 1.0034×
  (control), Q4_K_M 1.0309×, Q6_K 1.0425×, Q5_K_M 1.0402×, Q4_0 1.0369×,
  Q4_1 1.0383×, Q5_0 1.0373×, Q5_1 1.0184×; 7B Q4_K_M 1.0088×, Q5_K_M 1.0030×,
  Q4_0 1.0101×. A2000 5-cell regression (fixture #1074, bars ≥0.99): 0.6B Q4_0
  1.0236×, Q5_0 1.0251×, Q5_1 1.0257×, Q5_K_M 1.0232×, 7B Q4_0 1.0056×.
- **Mutations** (run on A2000 against the new tests): (1) forcing
  `fused_a_pad40_ok` false fails three graph tests (map strictness, mode arms,
  packed KV) while the kernel test still passes; (2) making `pad40_skip_ok`
  ignore the mode-2 condition fails the mode-1 skip assertion; (3) changing the
  epilogue's `t_limit` to `nt` breaks the whole-plane byte comparison at
  `hd 64, nt 20` (`first difference at 640: 0x00 vs 0x5a`). Transcripts:
  `nuc11:~/nuc11-1065/mut{1,2,3}.log`.
- **Docs/contracts**: links, line anchors (0 misses), pins, counts, hashes,
  includes, env vars, baselines, support matrix, launch-site fixture (176),
  `bench_matrix --selftest` all pass.

## 7. Decision and hand-off

#1081 is implemented and accepted; no environment default, gate-set value,
quantization format or `W_dsc` opt-in decision changed. The fusion is gated by
the existing MMQ A-fuse mode and falls back to mode 1 / ordinary attention when
the window or launch is ineligible. Non-256 attention widths (Qwen2.5-0.5B 896)
remain on the standalone prepass and are handed off to **#1084**. Prefill-capture
replay follows the existing warmup/opt-in protocol; the new tests cover the
direct routes, packed staged KV and the skip-failure fallback.

## 8. Reproduction and artifacts

```sh
python3 scripts/bench_matrix.py run \
  --config scripts/bench_cells/1081-a2000.toml --out /tmp/bench-1081-a2000 \
  --gpu GPU-486e000f-774b-addd-049c-d4543516f352 \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=$HOME/nuc11-1010/bin/llama-bench-ca3d5a3e1/llama-bench \
  --binary minfer_baseline=$HOME/nuc11-1065/bin/minfer-1072-final \
  --binary minfer_candidate=$HOME/nuc11-1065/bin/minfer-1081-cand \
  --strict-bars --nsys /usr/local/bin/nsys

python3 scripts/bench_matrix.py run \
  --config scripts/bench_cells/1081-gb10.toml --out /tmp/bench-1081-gb10 \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary minfer_baseline=/tmp/1072-bin/minfer-gb10-final \
  --binary minfer_candidate=/tmp/1081-bin/minfer-gb10-cand \
  --strict-bars --nsys /usr/local/bin/nsys
```

Artifacts: A2000 `nuc11:~/nuc11-1065/bench-1081-a2000/` (summary, logs,
identity, nsys CSV), `/tmp/bench-1081-a2000/`, `/tmp/nsys-1081-a2000/`; GB10
`/tmp/bench-1081-gb10/` and `/tmp/bench-1081-reg-gb10/`.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
