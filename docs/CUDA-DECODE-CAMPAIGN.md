# The CUDA decode campaign — the problem, the principles, and what is left

> **This page is the argument; the `cuda_optimization_steps/` records are the evidence.** The prefill
> counterpart is [`CUDA-PREFILL-GEMM-CAMPAIGN.md`](./CUDA-PREFILL-GEMM-CAMPAIGN.md); this page holds the
> decode line's model: what is bandwidth-bound, what is shape- and launch-bound, what was landed or
> falsified, and what is left.
>
> Tickets: [#1105](https://github.com/yusiwen/minfer/issues/1105) (**closed** — Qwen3-0.6B decode gap
> umbrella), [#1107](https://github.com/yusiwen/minfer/issues/1107) (closed — shape gates),
> [#1108](https://github.com/yusiwen/minfer/issues/1108) (closed — small/medium-id MMVQ geometry),
> [#1109](https://github.com/yusiwen/minfer/issues/1109) (closed — Qwen3 mixed-quant QKV norm fusion),
> [#1135](https://github.com/yusiwen/minfer/issues/1135) (open — Qwen3 Q8_0 homogeneous concat epilogue;
> landed partial in [record 217](./cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md), primary
> ratio bars missed), [#1142](https://github.com/yusiwen/minfer/issues/1142) (open — positions/cells
> i32 memo; landed partial in [record 218](./cuda_optimization_steps/218-positions-cells-i32-memo.md),
> Q4_K_M bar passed, Q8_0 primary bar missed; docs drift #1141 fixed),
> [#1143](https://github.com/yusiwen/minfer/issues/1143) (Q4_K `od=1024` geometry — measured negative,
> [record 220](./cuda_optimization_steps/220-q4k-decode-geometry-negative.md); layout follow-up
> [#1151](https://github.com/yusiwen/minfer/issues/1151)),
> [#1182](https://github.com/yusiwen/minfer/issues/1182) (closed — decode `rms_norm_quant_pad40` one-pass
> fusion + hidden-dim block; landed in [record 232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md)),
> [#1185](https://github.com/yusiwen/minfer/issues/1185) (closed — decode attention-output pad40 fusion into
> `gqa_attn_split_combine`; landed in [record 233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md)),
> [#1189](https://github.com/yusiwen/minfer/issues/1189) (closed — decode residual add fused into
> `rms_norm_quant_pad40`; landed in [record 234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md)),
> [#1228](https://github.com/yusiwen/minfer/issues/1228) (closed — fuse the hd-128 f16 decode
> split attention partial+combine into one launch; landed in
> [record 245](./cuda_optimization_steps/245-attn-split-fused-launch.md)),
> [#1110](https://github.com/yusiwen/minfer/issues/1110) (Q5_K decode v1/v2 shape table — landed,
> [record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md); 7B Q5_K_M 1.024× llama, crosses parity),
> [#1111](https://github.com/yusiwen/minfer/issues/1111) (closed — Q5_0 / 0.5B,
> [record 214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md)),
> [#851](https://github.com/yusiwen/minfer/issues/851) (closed — hd-64 f16/f32 four-cell decode
> attention + shared combine, [record 221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md);
> 0.5B depth-2048 decode 1.0606× baseline / 0.9609× llama),
> [#848](https://github.com/yusiwen/minfer/issues/848) (closed — hd-128 packed decode takes the
> 4-warp hybrid body, [record 222](./cuda_optimization_steps/222-hd128-packed-hybrid.md);
> depth-2048 decode 1.0948× baseline, q8_0/f16 ratio 0.9758× → 1.0666×, prefill unchanged),
> [#849](https://github.com/yusiwen/minfer/issues/849) (closed — q8_0 KV stays an explicit opt-in;
> the auto policy never selects it, [record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md)).
> Cross-GPU closure: [#1069](https://github.com/yusiwen/minfer/issues/1069) redirected to
> [#1170](https://github.com/yusiwen/minfer/issues/1170) (A2000 7B default prefill), #1070 closed,
> [#1071](https://github.com/yusiwen/minfer/issues/1071) closed with decision (c) (Turing f16
> fallback accepted; provenance Measured) — record [227](./cuda_optimization_steps/227-a2000-turing-closure.md).
> #1170 closed with decision (b): the existing wide 128×128 Q4_K kernel measured negative (0.644× /
> 0.586× llama vs the BT arm's 0.9275×), the A2000 7B default-prefill residual is **accepted**
> (validation card) and the kernel campaign redirected to
> [#1209](https://github.com/yusiwen/minfer/issues/1209) — record
> [240](./cuda_optimization_steps/240-a2000-prefill-bt-wide-negative.md).
>
> **Measurement stamp update (2026-12-30)**: the Qwen3-0.6B Q8_0/Q4_K_M decode rows now come from
> record [239](./cuda_optimization_steps/239-packed-hybrid-regime.md)'s f16-KV control window and the
> other seven decode cells from record [237](./cuda_optimization_steps/237-attn-split-live-sibling.md)'s;
> the paragraph below is the historical mapping before those windows.
>
> **Measurement stamp update (2026-12-31)**: the Qwen3-8B Q8_0 decode row now comes from record
> [244](./cuda_optimization_steps/244-q80-concat-p32-plane.md)'s window (28.90 → 29.37 tok/s =
> 1.0163× baseline / 1.0128× llama); the other eleven decode cells keep the record-239/237 windows
> above. The 8B Q8_0 prefill cell stays record 226.
>
> **Measurement stamp update (2027-01-01)**: the Qwen3-0.6B Q8_0 decode row now comes from record
> [245](./cuda_optimization_steps/245-attn-split-fused-launch.md)'s window (311.99 → 315.68 tok/s =
> 1.0118× baseline / 1.0485× llama; same-binary fused vs `MINFER_NO_ATTN_FUSE=1` 1.0078×); the
> other eleven decode cells keep the record-244/239/237 windows above. The 0.6B Q8_0 prefill cell
> stays record 218.
>
> **Measurement stamp**: the current README decode rows are record
> [226](./cuda_optimization_steps/226-qwen3-4b-8b-rows.md) for the four Qwen3-4B/8B rows (the 8B
> Q8_0 decode cell now record [244](./cuda_optimization_steps/244-q80-concat-p32-plane.md))
> (2026-12-29, `dgxspark`, GB10 sm_121, CUDA 13.0, llama.cpp `ca3d5a3e1`, minfer binary `d23dc2cc…`,
> master `386551a`; 18 mixed + 18 concat layers on Q4_K_M, 36 concat on Q8_0; zero plane skips),
> record [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md) for the two Qwen3-0.6B rows
> (2026-12-28, binary `7ba63973…`, #1142 positions/cells i32 memo after #1135/#1108/#1109), record
> [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md) for the Qwen2.5-7B Q5_K_M row
> (2026-12-28, binary `2dea89ed…`, #1110 q5_K decode v1/v2 shape table) and record
> [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) for the other five non-Qwen3 rows
> (2026-12-27, binary `1bd1216c…`, the combined #1108 shape table + #1109 mixed-quant QKV epilogue
> window; #1108 baseline [record 215](./cuda_optimization_steps/215-small-id-mmvq-shape-table.md)). The previous README decode
> rows are record [217](./cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md) (2026-12-28,
> binary `a66d02e4…`, #1135 concat epilogue), record
> [214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md) (2026-12-27, binary
> `43401a8e…`, after the #1111 Q5_0 MMVQ path), then
> [209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md) (2026-12-24, binary `977384ef…`,
> after the #1107 `nt == 1` shape gates landed), then
> [204](./cuda_optimization_steps/204-qwen3-readme-performance.md) (2026-12-22, binary `610b0bbc…`);
> the 2026-12-22 shape-gate probe is record
> [205](./cuda_optimization_steps/205-decode-gate-probe.md) (scratch worktree off `31766d2`, 3 reps ×
> 1 run, direction-only; landed in record 209 with a tier-aware Q4_K floor). Numbers from other records
> are linked where they appear. The README six-row window is record
> [203](./cuda_optimization_steps/203-readme-performance-refresh.md); the full eight-row pre-gate window
> is record 204.

## 1. Where the gap is

Use the README Performance table (records 245, 244, 239, 237, 226, 219, 218 and 216) as the current
ledger. It covers GB10, the default CUDA path, an f16 key-value (KV) cache, `n_ctx=4096`, `pp2048`
prefill and `tg128` decode, with 3 reps × 5 strict alternating rounds and the same-window llama.cpp
`ca3d5a3e1`. The table below is the **record-204 pre-gate snapshot** used for the gap analysis; the
record-214 and record-209 updates follow it. Decode only:

| model | decode tg128 | vs llama | raw offload | effective GB/s* | verdict |
|---|---:|---:|---:|---:|---|
| Qwen2.5-7B Q4_0 | 56.72 | 1.047× | 4.43 GB | 251 | near roofline |
| Qwen2.5-7B Q4_K_M | 52.97 | 1.137× | 4.68 GB | 248 | near roofline |
| Qwen2.5-7B Q8_0 | 30.09 | 0.986× | 8.09 GB | 244 | near roofline, parity |
| Qwen2.5-14B Q4_K_M | 25.32 | 1.066× | 8.98 GB | 227 | near roofline |
| Qwen2.5-7B Q5_K_M | 35.20 | 0.867× | 5.44 GB | 191 | below — gate + q5_K kernel |
| Qwen2.5-0.5B Q4_K_M | 338.92 | 0.882× | 0.49 GB | 165 | below — Q5_0/Q8_0 mix + small-id |
| Qwen3-0.6B Q8_0 | 253.67 | 0.891× | 0.63 GB | 161 | below — id gate + small-id |
| Qwen3-0.6B Q4_K_M | 273.35 | 0.764× | 0.39 GB | 107 | below — gates + small-id + mixed QKV |

\* Effective GB/s = raw offload bytes × decode tok/s, the same crude denominator for both engines. It
includes embedding rows that a decode does not stream, and for Qwen3's tied embedding it also includes
the rows the output projection does stream. So it is a ranking/roofline aid, not a byte-accurate
measurement. The raw offload values are the README memory column's input; see §7.

<figure class="book-figure">{{#include figures/151-dcp-effective-bandwidth.svg}}</figure>

*Figure 151.1 - GB10 decode effective bandwidth against the 273 GB/s roofline. The four large-shape rows sit at 83-92 % of it; 7B Q5_K_M at 70 % and the three small-model rows at 39-60 % are not DRAM-bound.*

The picture splits cleanly:

- **Four rows are at or near the memory roofline.** The GB10 class is ~273 GB/s. An empty kernel that
  only reads weights measured **252.7 GB/s** (93 % of theoretical) in record [06](./cuda_optimization_steps/06-decode-mmvq-8e.md).
  7B Q4_0 (251), 7B Q4_K_M (248), 7B Q8_0 (244) and 14B Q4_K_M (227) sit at **83–92 %** of the roofline
  and at 0.99–1.14× llama. Additional weight-streaming work here has a small ceiling.
- **Four rows are not bandwidth-bound.** 7B Q5_K_M (191 GB/s, 70 %) and 0.5B/Qwen3 (107–165 GB/s,
  39–60 %) sit well below the roofline. Their gaps are **shape gates, lane occupancy, quant mixes,
  QKV/KV launch structure**. Those are the subject of §2 and the probe in §4.
- **At tg128 the attention share is small.** A probe-binary nsys profile of the two Qwen3 cells shows
  the quantized matrix-vector multiply (MMVQ) weight kernels at **78–81 %** of GPU kernel time and split-KV attention at ~**4 %**; norms, quantize,
  add, rope/store and other kernels hold the rest (~19–22 %). Attention grows with context and is the
  long-context front (§2.5), not the first-order term at 128 tokens.

**Record 214 update (2026-12-27).** Q5_0 decode joined the MMVQ family (raw 22-B blocks, direct
dp4a, no plane) with the one-warp-per-row / 8-rows-per-block `q5_0_q8_mmvq_r8` geometry for
id ≤ 1024 (#1111). The formal A/B window (`1111-gb10.toml`) measured 0.5B Q4_K_M **361.7 → 400.8
tok/s (+10.8 %) = 0.992× llama** (404.1; baseline 0.895×). The README refresh
(`readme-perf-gb10.toml`, record [214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md) §5)
measured **360.0 → 396.9 tok/s (+10.2 %) = 0.891× → 0.993× llama** (399.9). The Q5_0 controls
gained **+21.4 %** (0.5B Q5_0) and **+20.2 %** (Qwen3-0.6B Q5_0), while prefill was flat (1.0008×)
and the Q4_0 control 1.0004×. Q5_0's decode kernel share fell **42.7 % → 35.2 %**, and its stream
reached ~202 GB/s (target ≥ 180 GB/s). The remaining 0.5B gap is the f16 hd64 attention (#851),
the Q8_0 small-id path (`output` + 12 `attn_v`, 28.3 % of kernel time; #1108), and ~2.1 %
standalone activation quantize. The README window re-ran its 7B Q8_0 and 14B cells after
page-cache pressure skipped optional planes ([#1133](https://github.com/yusiwen/minfer/issues/1133)).
The clean values are the ones in record 214 §5. The visibility side is now structured:
`minfer bench -o json` reports `optional_planes`, and the README fixture requires zero skips
([record 224](./cuda_optimization_steps/224-optional-plane-skip-visibility.md)).

**Record 216 update (2026-12-27).** The combined #1108 + #1109 window (record
[216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md); #1108 baseline
[record 215](./cuda_optimization_steps/215-small-id-mmvq-shape-table.md)) re-measured all eight README
rows. Qwen3-0.6B Q4_K_M decode rose from record 214's 0.844× to **0.987×** llama (362.9 vs 367.5
tok/s; prefill 1.318×). The #1108 small-id MMVQ shape table lifted the q4_K/q6_K matmul kernels, and
#1109 folded the 14 mixed-QKV layers' per-head Q/K norm, Rotary Position Embedding (RoPE) and K/V store into one
`attn_norm_rope_store_f32` epilogue. The result: full decode census **633 → 549 launches/token**
(−84/token; QKV spine 196 → 126, −70), replaced-kernel group **106.26 → 41.54 µs/token** (−64.7 µs),
bit-identical to the unfused chain. Qwen3 Q8_0 decode is 0.965× (record 214 0.962×); 7B Q4_K_M 1.118×, 7B Q5_K_M
0.951×, 7B Q4_0 1.031×, 0.5B 0.994×, 7B Q8_0 0.975× and 14B 1.047×; prefill 1.055–1.318×. As in
record 214, the 14B and 7B Q8_0 cells were re-run after page-cache pressure skipped optional planes
([#1133](https://github.com/yusiwen/minfer/issues/1133)); the clean rerun cells are in the table (now
protected by `readme-perf-gb10.toml`'s `require_zero_plane_skips`, record
[224](./cuda_optimization_steps/224-optional-plane-skip-visibility.md)). The formal A/B bars are in
record 216 §4.2.

**Record 217 update (2026-12-28).** [#1135](https://github.com/yusiwen/minfer/issues/1135) folded the
homogeneous concat `FusedQkvNorm` tail into `attn_norm_rope_store_f32` on CUDA f32/f16 KV and preserved
the pre-norm `MmqCache` plane. Concat layers went 5 → 2 launches, decode census **Q8_0 563 → 479/token**
(19,142 → 16,286 over 34 forwards) and **Q4_K_M 549 → 507/token** (18,666 → 17,238); prefill unchanged
(1,300). Qwen3-0.6B Q8_0 decode **0.965× → 0.972×** llama (293.7 vs 302.2 tok/s; baseline 288.0 =
1.0198×), Q4_K_M **0.987× → 0.990×** (380.3 vs 384.0; baseline 375.7 = 1.0121×); prefill 1.223× /
1.317×. The primary Q8_0 bars (≥ 1.00× llama, ≥ 1.03× baseline) were **missed**; Q4_K_M's ≥ 1.00× gain
bar passed, controls (1.0000×/1.0032× prefill, 0.5B 0.9998×, 7B 1.0000×, 14B 1.0008×) and greedy
identity passed; all six nsys `expect` sets passed. The removed tail kernels saved ~67.5 µs/token
(Q8_0) and ~30.8 µs/token (Q4_K_M), matching the wall deltas. The captured graph does not pay a
per-launch host gap. Bitwise logits/KV (f16 + f32), packed q8_0 concat arm unchanged. Record 217 §4.2.
#1135 remains open for the remaining Q8_0 gap ([#1142](https://github.com/yusiwen/minfer/issues/1142) is
the next candidate).

**Record 209 update (2026-12-24).** The `nt == 1` gates landed (Q8_0 `id >= 256`; Q5_K/Q6_K
`od*id >= 100k`; Q4_K tier-aware, GB10 256 / elsewhere 2048) and the README decode ledger was refreshed
in the same window (record [209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md) §6; candidate
`977384ef…`, llama `ca3d5a3e1`). Decode is now **1.104×** (7B Q4_K_M), **1.021×** (7B Q4_0), **1.041×**
(14B Q4_K_M), parity **0.990×** (Qwen3 Q8_0), behind **0.891×** (0.5B), **0.819×** (Qwen3 Q4_K_M),
**0.941×** (7B Q5_K_M) and **0.978×** (7B Q8_0). Formal pre-registered 5-round bars: all gain bars pass;
three GB10 ratio bars missed (Qwen3 Q4_K_M 0.8308×, 0.5B 0.8938×, 7B Q5_K_M 0.9373×; causes in record
209 §4/§7) and the 0.6B Q8_0 pp2048 prefill control missed formally at 0.9943× (recheck 1.0004×); A2000
all bars pass while its Q4_K floor stays 2048. The remaining gap is lane occupancy / Q5_0 / mixed-QK,
not the gates.

The Qwen2.5-7B Q4_K_M and 14B rows are the historical success of the D/D4 campaign (record
[76](./cuda_optimization_steps/76-d4-4-dpl-q6k-final.md) §2): 7B tg128 51.20 (1.074×) and 14B 24.57
(1.018×) at the campaign's close. The 2026-12-22 window is slightly faster (52.97 / 25.32) because
#1100 removed the per-step remap (record [202](./cuda_optimization_steps/202-decode-remap-memgetinfo.md)).
The small models and Q5_K_M were never brought through the same D-campaign closure; Q5_K_M's
shape selector has landed as #1110 ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md); 7B Q5_K_M crosses parity at 1.024× llama),
while the small-model and 0.5B attention work remains.

## 2. The model

The principles below are the ones that have survived measurement. Each has a falsified sibling in §3;
the model is worth stating because it says which future interventions can work, and which ones are
known to be dead ends even when they move a counter.

### 2.1 What one decode token costs

For `tg128` (one token at a time, short context), a decode step is:

```
step time ≈ weight stream bytes / achieved bandwidth
          + attention (reads KV rows; grows with position)
          + fixed per-step work (norms, activations, quantize, launches, graph replay)
```

The weight term dominates the large-shape rows. 7B Q4_K_M moves ~4.7 GB of raw weights per token, takes
18.9 ms and sustains ~248 GB/s (91 % of the 273 GB/s roofline). The small models move 0.39–0.63 GB; at
250 GB/s that is 1.6–2.5 ms, yet the 2026-12-22 baseline takes 2.9–3.9 ms/token (338.9, 253.7 and
273.4 tok/s for 0.5B / Qwen3 Q8_0 / Qwen3 Q4_K_M). The probe's 355.6 / 279.9 / 309.9 tok/s are
still 2.8–3.6 ms. The difference is the **fixed and shape-dependent** work that a roofline does not
model. The prefill
campaign's lesson generalises: when the wall is below the roofline, do not ask for a bigger tile or a
faster DRAM path; find what is not streaming.

Record [06](./cuda_optimization_steps/06-decode-mmvq-8e.md) established the first decode rule: the
f32-activation kernel ran at ~46 % of platform bandwidth because its 2-warps × 4-rows geometry kept
only ~28 K threads in flight. Porting llama.cpp's **one-output-row-per-256-thread-block** MMVQ
geometry raised concurrency ~32× and gave +74–77 % per matmul. That geometry is right for large `id`;
it is the wrong shape for small `id`, as §2.2 shows.

### 2.2 Shape gates and lane occupancy

The nt==1 MMVQ kernels map **one output row to one 256-thread block** and distribute the row's
`id`-dependent units over the block. Active lanes per block therefore fall with `id`:

| kernel | unit mapping | active lanes per 256-thread block |
|---|---|---:|
| `q4_k_q8_mmvq_v2` (v1 on partial tails) | `npair = id/64` | id 896 → 28 (v1; 896 % 256 ≠ 0), **id 1024 → 16**, id 2048 → 32, **id 3584 → 56**, id 18944 → 296 |
| `q5_k_q8_mmvq` v1 / `q5_k_q8_mmvq_v2` (#1110 shape table) | v1 `id/32`; v2 `npair = id/64` | id 1024 → **32** (v1), id 2048 → 64 (v1), id 3072 → 96 (v1), **id 3584 → 112** (v1), id 18944 → 296 (v2) |
| `q6_k_q8_mmvq_v2` / dpl / pf | `npair = id/32` | id 1024 → **32**, id 3072 → 96, id 3584 → 112, id 18944 → 592 |
| `q8_0_q8_mmvq` / `q8_0_p32_q8_mmvq` | `nb = id/32` | id 896 → **28**, id 1024 → **32**, id 2048 → 64, id 3584 → 112 |

At id 1024 (Qwen3-0.6B's hidden width) a q4_K v2 block runs **16/256** active lanes, and q6_K/Q8_0
run 32/256. At id 3584, which is the 7B attention and feed-forward network (FFN) intermediate width, q4_K v2 runs 56/256. Q5_K has its own
shape table since #1110 ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)): `q5k_decode_uses_v1` (`src/cuda/methods/dispatch.rs:259`)
is `id % 256 != 0 || id <= 8192`, and both the `nt == 1` and `nt 2..=8` q5_K wrappers read it
through `q5k_use_v2` (`src/cuda/methods/mmvq.rs:985`). Full
super-blocks up to `id = 8192` take the v1 sub-block kernel (`id/32` lanes: **112/256** at id 3584,
32/256 at id 1024). Partial tails take v1, and v2 is kept above 8192 for the 7B homogeneous-layer
`ffn_down` (`od=3584, id=18944`, 296 pairs; v2 measured 1.9 % faster there). `od` does not enter
the predicate: every measured `od` at a given `id` agreed on the sign and magnitude of the v1/v2
ratio. On the baseline node trace, v1 measured 1.07–1.17× faster per launch at the 7B `id = 3584`
shapes and 1.16–1.34× at Qwen3-0.6B ids 1024–3072. The tied Qwen3 lm_head (151,936 rows, id 1024)
alone is ~20 % of the small model's weight bytes and runs at 32/256. That is why the historical
dispatch gates existed (`id >= 2048` for Q4_K/Q8_0; `od*id >= 24M` for Q5_K; `>= 4M` for Q6_K), and
why the 8e-era microbench saw small shapes lose to the f32 kernels: at 1–2 units per thread, the
uncoalesced q5/q6 byte loads are exposed. The #1107 `nt == 1` shape gates (`od*id >= 100_000` for
Q5_K/Q6_K) are unchanged; the #1110 table only picks which q5_K MMVQ kernel runs once the gate
passes.

The 2026-12-22 probe (record 205) shows two things:

1. **The gates are now too conservative**: lowering only the nt==1 gates moves Qwen3-0.6B Q4_K_M
   273.35 → 309.89 (+13.4 %), Qwen3-0.6B Q8_0 253.67 → 279.88 (+10.3 %), Qwen2.5-0.5B Q4_K_M
   338.92 → 355.59 (+4.9 %) and Qwen2.5-7B Q5_K_M 35.20 → 39.33 (+11.7 %), while controls move
   +0.4–0.8 %; see §4.
2. **The gates are not the whole fix**: even after lowering them, Qwen3-0.6B Q4_K_M is 0.866× llama
   and 0.5B is 0.925× (both since lifted by #1108/#1109 and #1111; records 214–216). The same
   one-row-per-block geometry still leaves only 16–32 lanes
   active at hidden 1024 / 896. A shape-dependent geometry is the next lever (#1108): for example, one
   row per warp and 8 rows per block (32 lanes × 32-element units = all lanes live at id 1024; 28/32
   at id 896), plus 2–4 rows per block for medium id. `MINFER_MMVQ_V1=1` is a direct hint: at id 3584
   its `id/32` sub-units double the active lanes and make q5_K faster (39.33 → 42.64, 1.051× llama),
   while q4_K prefers v2 at large shapes (53.38 vs 50.20 on 7B Q4_K_M) because v2 reads each weight
   byte once. The selector must be per type and shape, not global. That is what #1110 landed for q5_K
   ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)): `q5k_decode_uses_v1` (`src/cuda/methods/dispatch.rs:259`) picks v1 for partial
   tails and `id <= 8192`, and v2 above (7B `ffn_down` id 18944 stays v2). q4_K/q6_K keep the
   unchanged selection (`mmvq_v2`; q6_K's dense split-plane path still runs ahead of it).
   `MINFER_MMVQ_V1=1` still forces v1 where the shared `mmvq_v2` gate applies.

A third, related effect is **wave/block count**. For a fixed `od`, fewer active lanes per block means
more idle warps resident per streaming multiprocessor (SM). The probe's nsys shows the two Qwen3 cells are weight-MMVQ-bound even
after the gates, so the small-id geometry is the right second step, ahead of attention or scheduler
work.

### 2.3 The quant mix is not the filename

The cache files are named after the quantizer request, not the per-tensor types. Two examples matter
for decode:

**Qwen3-0.6B Q4_K_M** (`qwen3-0.6b-q4_k_m.gguf`, 28 layers, hidden 1024, ffn 3072, 16 q / 8 kv heads,
head dim 128, tied embeddings):

| tensor | type | `[in,out]` | decode path after #1107 gates |
|---|---|---|---|
| `attn_q`, `attn_k`, `ffn_gate`, `ffn_up` | q4_K | 1024×2048 / 1024×1024 / 1024×3072 (×2) | Q4_K MMVQ (was f32 fallback); id gate was the blocker |
| `attn_output` | q4_K | 2048×1024 | Q4_K MMVQ (id 2048 already passed) |
| `attn_v`, `ffn_down` | q6_K | 1024×1024 / 3072×1024 | Q6_K MMVQ after the small-shape gate; otherwise padded f32 |
| `token_embd` (tied, also lm_head) | q6_K | 1024×151936 | Q6_K MMVQ, id 1024 → 32/256 lanes |

**Qwen2.5-0.5B Q4_K_M** (24 layers, hidden 896, ffn 4864, 14 q / 2 kv heads, head dim 64) is **not a
plain Q4_K file**. Row size 896 is not a multiple of the K-quant 256-element super-block, so every
896-wide tensor is Q5_0 or Q8_0, and only `ffn_down` is a K-quant. The file is a
**Q5_0/Q8_0/Q6_K/Q4_K** mix: 12 layers carry five Q5_0 matmul tensors + one Q8_0 (`attn_v`) + one
Q6_K (`ffn_down`), and 12 carry six Q5_0 (adding `attn_v`) + one Q4_K (`ffn_down`). `token_embd`
is Q5_0 and `output` is Q8_0:

| tensor | type | `[in,out]` | decode path today |
|---|---|---|---|
| `attn_q`, `attn_k`, `attn_output` | q5_0 | 896×896 / 896×128 / 896×896 | Q5_0 MMVQ (#1111; r8 at id 896) |
| `ffn_gate`, `ffn_up` | q5_0 | 896×4864 (each) | Q5_0 MMVQ (#1111; r8 at id 896) |
| `attn_v` | q8_0 or q5_0 | 896×128 | Q8_0 MMVQ (12 layers) or Q5_0 MMVQ r8 (12 layers) |
| `output` | q8_0 | 896×151936 | Q8_0 MMVQ after #1107 (raw at id 896; p32 for id≥2048) |
| `ffn_down` | q6_K or q4_K | 4864×896 | Q6_K/Q4_K MMVQ (12 layers each) |
| `token_embd` | q5_0 | 896×151936 | gather only |

**Qwen2.5-7B Q5_K_M** (hidden 3584, ffn 18944) is a **mixed-layer** file. Every layer has q5_K on
attn_q/k/output and ffn_gate/up, and 14 of 28 layers also have q5_K on attn_v and ffn_down (the
other 14 have q6_K there; `output` is q6_K). Those 14 all-q5_K layers take the fused QKV launch
(`od=4608, id=3584`), while their ffn_gate/up run unfused (`od=18944, id=3584`) and their q5_K
`ffn_down` (`od=3584, id=18944`) is the shape that stays on v2 in the #1110 table. The other 14
layers launch q5_K attn_k separately (`od=512, id=3584`). Its attn_q/o (12.85 M) and attn_k/v
(1.84 M) were below the old Q5_K/Q6_K gates (before #1107). Qwen2.5-7B Q4_K_M and 14B Q4_K_M have
hidden widths ≥ 3584, so their large tensors all passed the gates and sat near the roofline. That
is why "7B is fast" never implied "small models are fast".

The practical rule: **read the tensor census, not the filename.** A fix for "Q4_K_M" that only tests
Qwen2.5-7B will miss Qwen3-0.6B's q4_K/q6_K mix and 0.5B's Q5_0/Q8_0/Q6_K/Q4_K mix entirely.

### 2.4 Launch and fusion budget

A decode step executes a graph, and each node is a kernel launch (or graph-replay node). A pre-fusion
`--dump-graph-json` Qwen3-0.6B decode graph has **571 nodes** (197 `matmul`, 57 `rms_norm`, 56
`qk_norm`, 56 `rope`, 28 `kvcache_store`, 28 `kvcache_load`, 28 `attn`, 56 `add`, 28 `silu` + 28 `swiglu`,
3 `get_rows`, 6 `input`; probe binary). CUDA Graph capture/replay is on by default (record
[CUDA-BACKEND-DESIGN](./CUDA-BACKEND-DESIGN.md) §4.8), so host launch overhead is largely hidden. The
remaining launch cost is **GPU-side node gaps and the nodes' own kernels**, which is why fusions still
matter at 3–4 ms/token.

The fusion family, and where Qwen3 differs:

- **FusedQKV** (`Op::FusedQKV`, class 1): homogeneous q/k/v → one concat matmul + one epilogue
  (`attn_rope_store_f32`). Qwen2's `Op::QkvBiasRopeStore` (D3-8, record
  [73](./cuda_optimization_steps/73-d3-8-fusedqkv-port.md)) is the class-2 fallback: three separate
  matmuls + one fused epilogue for mixed quant types. D3-8 removed **310 launches/step** at 14B @3254
  and gained +3.11 % on 14B tg128, +1.2 % on 7B.
- **FusedQkvNorm** (Qwen3, GitHub issue #200): one concat matmul + per-head QK-norm + no-bias
  RoPE+store; it is gated by `concat_rows_feasible`, which **requires wq/wk/wv to share one quant
  type**. Qwen3-0.6B Q8_0 takes it. **Qwen3-0.6B Q4_K_M (q4_K q/k, q6_K v) cannot** and falls to the
  unfused chain. nsys on the probe binary sees `rope_f32`/`store_kv_f16` on Q4_K_M but not on Q8_0;
  non-weight kernel time is ~22 % vs ~19 % (attention ~4 % in both). **Landed in #1109** (record 216):
  `FusedQkvNormWeights::Mixed` + `attn_norm_rope_store_f32` fold the 14 mixed layers' per-head Q/K
  norm, no-bias RoPE and K/V store into one launch. Full decode census 633 → 549/token, bit-identical,
  replaced-kernel group 106.26 → 41.54 µs/token. **#1135 (record 217)** then folded the homogeneous
  concat class into the same epilogue for f32/f16 KV and preserved its pre-norm `MmqCache` plane:
  concat layers 5 → 2 launches, full census Q8_0 563 → 479 and Q4_K_M 549 → 507/token, bitwise. The
  Qwen3 Q8_0 target remains open. Record 217 measured **0.972× llama / 1.0198× baseline**, missing
  both primary ratio bars; the remaining gap is tracked in #1135 and D2 (#1142).
- **FusedFFN** (gate+up concat) and **fused producer quantize** (D3-5, record
  [70](./cuda_optimization_steps/70-d3-5-fused-producer-a-quantize.md); rms wide-block + positions
  memo in D3-7, record [72](./cuda_optimization_steps/72-d3-7-attnv-mmvq-rms.md)) remove
  standalone quantize/rms launches. Qwen3's QK-norm and q6_K shapes interact with these caches.
- **Weight planes are not fusions.** q8_0 p32 split planes (record
  [104](./cuda_optimization_steps/104-q80-p32-split-plane.md)), q6_K dense split-plane (D4-4, record
  76) and q6_K padded repack change how the stream is loaded, not how many nodes run. q8_0 p32 keeps
  total traffic at 34 B/block (payload 32 B + d 2 B) and costs ~+94 % of the q8_0 weight bytes in
  memory. On the probe, `no-p32` 277.41 vs p32 279.88 on Qwen3-0.6B Q8_0 (+0.9 %), so p32 is a
  modest small-model decode win at a large memory cost: a policy choice, not a first-order lever.
- **Tried and closed**: programmatic dependent launch (PDL) was integrated, bitwise-validated and
  reverted at −1.8/−2.6 % because early-launch co-residency taxed attention/lm_head more than the
  ~2 µs/launch pool. A fused gate+up+SwiGLU+q8 kernel measured +28 % slower due to wave quantization
  and exposed per-row latency (record [76](./cuda_optimization_steps/76-d4-4-dpl-q6k-final.md), L2/L3).
  Do not repeat either without a new mechanism.

### 2.5 Attention and KV

Decode attention is a split-KV reduction over the cached rows (`gqa_attn_split_partial` + combine).
The model:

- **At short context** (tg128) attention is ~4 % of GPU time on the Qwen3 cells; weights dominate.
- **At long context** attention grows linearly with KV length. D1/D2/D4-3 (records
  [65](./cuda_optimization_steps/65-d1-decode-attribution.md), [66](./cuda_optimization_steps/66-d2-kv-register-staging.md),
  [75](./cuda_optimization_steps/75-d4-3-attention-attempt2-artifact.md)) established that the KV
  scan is the only slice that grows with context. They also corrected the llama.cpp target: llama-bench's
  decode `fattn-vec` covered only ~8 % of KV rows at 3.3K, so the honest llama attention is ~2.0–2.1
  TB/s (~1.7 ms/step at 14B @3254). minfer's 3.32 ms is ~1.9× off, not 4.9× as the artifact implied.
  The D4-3 rewrite attempt missed its bar and was not landed.
- **Geometry by head dim**: at hd 64, f16/f32 decode ran the shared 1-warp body with only lanes 0–15
  live. **#851 landed the four-cells-per-warp lever for f16/f32** (the shape the packed q8_0 arm got
  in #847/record [112](./cuda_optimization_steps/112-c4-packed-decode-four-cells-per-warp.md)):
  record [221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md) takes f16 attention
  21.06–21.18 → 14.37–14.40 µs/layer and the 0.5B Q4_K_M depth-2048 decode step 349.9 → 371.1 tok/s =
  1.0606× baseline / 0.9609× llama, with the empty-KV README row flat (1.0053×), f32 KV 1.0805× and
  the packed q8_0 arm 1.0040× (shared-weight combine only). At hd 128 **#848 landed the same
  4-warp hybrid geometry for the packed q8_0 cell** (record
  [222](./cuda_optimization_steps/222-hd128-packed-hybrid.md)): depth-2048 decode 218.57 → 239.28
  tok/s = **1.0948× baseline**, q8_0/f16 throughput 0.9758× → **1.0666×**, attention kernel
  44.5 → 30.6 µs/layer (the packed hybrid runs 27.5 µs vs f16's 39.4 µs); prefill is unchanged
  (q8_0/f16 0.9515× → 0.9561×). With both decode columns measured, [#849](https://github.com/yusiwen/minfer/issues/849)
  decided ([record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md)) that q8_0 stays an
  explicit opt-in: the auto policy never selects the packed cache.
  The 0.5B row carries #851's accumulation-order tolerance class alongside #1107/#1111.
- **Packed KV** is a format trade: 1.88× smaller than f16 and ~1.4 % faster decode at hd 64 (#112),
  with the prefill routes in records [107](./cuda_optimization_steps/107-c4-packed-q8-kv-cuda.md),
  [115](./cuda_optimization_steps/115-c4-packed-q8-kv-hd64-prefill.md),
  [116](./cuda_optimization_steps/116-c4-packed-q8-kv-once-per-layer.md). #849's policy question
  ("should it be auto-selected?") is decided in
  [record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md): no, it stays opt-in.

### 2.6 Numerics and tolerance

Decode has two correctness classes, and the choice of gate decides which one a cell is held to:

- **Bitwise**: same arithmetic and association (`q6_K` DPL vs padded, fused vs unfused with the same
  matmul grouping, `q8_0` p32 vs raw). These land with dump/greedy identity gates.
- **Tolerance**: switching f32 activations to **q8-quantized activations** in MMVQ, or changing an
  accumulation order. D3a (record [68](./cuda_optimization_steps/68-d3a-fattn-rewrite-rpw.md))
  calibrated the class: a decode `max|Δlogit| ≈ 0.38/0.39` is the inherent spread of any
  accumulation-order change. The operative gates are argmax, greedy-divergence, prefill-vs-decode
  separation and A/B series, not byte equality.

Lowering a shape gate moves a tensor from the f32 fallback to the q8-activation MMVQ path, and so from
exact-f32 small-shape numerics to the tolerance class. Existing tests deliberately pin exact f32 on
tiny Q8_0 shapes, so landing #1107 requires updating the affected assertion and carrying the tolerance
package. The probe in §4 did **not** run those gates and makes no landing claim.

The #1110 q5_K v1/v2 shape switch is in the second class: same q8 activations and integer dp4a,
different lane mapping and float accumulation order, so v1 and v2 are **not** bitwise-equal. Its
package is the v1/v2 kernel differential, the real-model logit/greedy tolerance and the `nt == 1`
vs `nt 2..8` bitwise identity ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)).

## 3. What landed and what was falsified

The decode line has three eras: the 8e/R2/R4 kernel foundations, the D1–D4-4 campaign that closed the
14B/7B large-shape gaps, and the q8_0/legacy-quant decode extension. The table keeps only levers that
changed a GB10 wall (or a kernel time the wall follows); falsified levers follow it.

| lever | verdict | key GB10 decode result | record |
|---|---|---|---:|
| 8o decode-start stall removal | LANDED | first decode step 724 → 35 ms (20×) | [04](./cuda_optimization_steps/04-decode-start-stall-8o.md) |
| 8e/8e② MMVQ (dp4a, llama launch table, shape gate) | LANDED | 7B decode +37 %; kernel +74–77 % | [06](./cuda_optimization_steps/06-decode-mmvq-8e.md) |
| R2 MMVQ weight-streaming rework (v2) | LANDED | 7B tg128 42.2 → 45.1; @2K 36.7 → 38.8 | [09](./cuda_optimization_steps/09-r2-mmvq-weight-streaming.md) |
| R4 split-attention dim-parallel rewrite | LANDED | @2K 39.2 → 43.2–45.1; tg128 45.1 → 47.5 | [10](./cuda_optimization_steps/10-r4-split-attention-dim-parallel.md) |
| D2 explicit K/V register staging | LANDED | @1641 47.2 → 48.2 (+2.0 %); kernel 34.1 → 19.4 µs | [66](./cuda_optimization_steps/66-d2-kv-register-staging.md) |
| D3-5 fused-producer decode A-quantize | LANDED | 14B tg128 +1.30 %, 7B tg128 +1.66 %; q8 quantize 4448 → 964 launches | [70](./cuda_optimization_steps/70-d3-5-fused-producer-a-quantize.md) |
| D3-7 Q6_K gate 24M → 4M + rms wide + positions memo | LANDED | 14B @3254 21.57 → 21.95 (+1.76 %); positions_i32 239.6 → 1.2 launches/step; rms 9.43 → 5.66 µs | [72](./cuda_optimization_steps/72-d3-7-attnv-mmvq-rms.md) |
| D3-8 FusedQKV / class-2 QkvBiasRopeStore | LANDED | 14B @3254 +1.63 %, tg128 +3.11 %; −310 launches/step | [73](./cuda_optimization_steps/73-d3-8-fusedqkv-port.md) |
| D4-4 q6_K dense split-plane (DPL) | LANDED (bitwise) | 14B tg128 23.28 → 24.57 (+5.53 %), 7B 47.55 → 51.20 (+7.68 %) | [76](./cuda_optimization_steps/76-d4-4-dpl-q6k-final.md) |
| q4_0/q8_0 decode joins MMVQ | LANDED | 7B Q4_0 1.045×; Q8_0 0.94× → 1.00× | [103](./cuda_optimization_steps/103-q40-q80-mmvq.md), [104](./cuda_optimization_steps/104-q80-p32-split-plane.md) |
| Packed q8_0 KV decode epilogue/geometry | LANDED | packed/f16 hd64 decode 1.239× → 1.0139×; Qwen3-0.6B q8_0 tg128 122.57 → 122.47 | [107](./cuda_optimization_steps/107-c4-packed-q8-kv-cuda.md)–[112](./cuda_optimization_steps/112-c4-packed-decode-four-cells-per-warp.md) |
| Qwen3 `FusedQkvNorm` (homogeneous q/k/v) | LANDED | one concat matmul + QK-norm + RoPE/store; Qwen3 Q8_0 path | issue #200, tests in `models/qwen3/graph/tests/cuda_fused.rs` |
| #1100 skip no-op decode remap | LANDED | 0.5B 228.0 → 339.6; 7B Q4_K_M 47.83 → 53.24; 111,721 → 427 `cudaMemGetInfo` | [202](./cuda_optimization_steps/202-decode-remap-memgetinfo.md) |
| README decode ledger (2026-12-22) | MEASURED | eight rows; Qwen3 rows 0.891×/0.764×; Qwen2.5 refreshed | [203](./cuda_optimization_steps/203-readme-performance-refresh.md), [204](./cuda_optimization_steps/204-qwen3-readme-performance.md) |
| 2026-12-22 shape-gate probe | MEASURED, landed in [209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md) | see §4 | [205](./cuda_optimization_steps/205-decode-gate-probe.md) |
| #1107 `nt == 1` decode shape gates | LANDED | Q8_0 `id >= 256`; Q5_K/Q6_K `od*id >= 100k`; Q4_K tier-aware (GB10 256, elsewhere 2048); GB10 formal gains +7.1/+11.5/+3.2/+11.9/+20.8/+8.1 %; A2000 all bars pass; 3 GB10 ratio misses recorded; tolerance-class exception | [209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md) |
| #1108 small/medium-id MMVQ shape table | LANDED | Q4_K half-warp r8 at `id<=1024 && od>=2048`; Q6_K dpl 64/128-thread blocks; Qwen3 Q4_K_M 313.86 → 355.30 tok/s (**1.132× baseline, 0.962× llama**); Q8_0 unchanged; bitwise | [215](./cuda_optimization_steps/215-small-id-mmvq-shape-table.md) |
| #1109 Qwen3 mixed-quant QKV epilogue | LANDED | 14 mixed layers 9 → 4 QKV-spine launches (196 → 126/token; full census 633 → 549); replaced group 106.26 → 41.54 µs/token; bit-identical; Qwen3 Q4_K_M README decode **0.844× → 0.987×** | [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| #1135 Qwen3 concat `FusedQkvNorm` epilogue + concat `MmqCache` | LANDED (primary bars missed) | concat layers 5 → 2 launches; Q8_0 563 → 479/token, Q4_K_M 549 → 507; Q8_0 0.965× → **0.972×**, Q4_K_M 0.987× → **0.990×**; bitwise; primary Q8_0 bars missed (1.0198× baseline / 0.9719× llama), Q4_K_M gain bar 1.0121× | [217](./cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md) |
| #1142 per-input positions/cells i32 conversion memo | LANDED (Q8_0 primary bar missed) | 84 → **4.00** conversions/token (exactly −80 launches/token): Q4_K_M 17,238 → **14,518** (507 → 427), Q8_0 16,286 → **13,566** (479 → 399), prefill 1,300 → 1,085; Q4_K_M tg128 **387.0 tok/s = 1.0233× baseline / 1.0201× llama** (bar ≥1.02 PASS, crosses parity); Q8_0 **296.8 = 1.0177× baseline / 0.9900× llama** (bar ≥1.02 MISS, separated); controls 1.0012×/1.0067× prefill, 0.5B 1.0227×, 7B 1.0041×, 14B 1.0027×; identity identical; bitwise logits + all 28 layers' KV | [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md) |
| #851 hd-64 f16/f32 four-cell decode attention + shared combine | LANDED | f16 attention 21.06–21.18 → **14.37–14.40 µs/layer** (partial 18.30 → 12.16, combine 2.78 → 2.21); 0.5B Q4_K_M depth-2048 decode **349.9 → 371.1 tok/s = 1.0606× baseline / 0.9609× llama** (baseline 0.9059×); empty-KV row 1.0053×; f32 KV 1.0805×; q8_0 KV 1.0040×; 12/12 bars; tolerance class (40-step max\|Δlogit\| 0.4898, argmax 40/40, greedy identical; verify/map-window bitwise); A2000 smoke +12.6 % at depth 2048 | [221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md) |
| #1110 q5_K decode v1/v2 shape table | LANDED | q5_K v1 for partial tails and full super-blocks `id <= 8192`, v2 above; 7B `id = 3584` shapes on v1, 7B `ffn_down` id 18944 stays v2; q4_K/q6_K unchanged; 7B Q5_K_M tg128 **43.8 tok/s = 1.0896× baseline / 1.0242× llama** (bars ≥1.05/≥1.00, crosses parity), Qwen3-0.6B Q5_K_M **337.5 = 1.1362×**, 14B Q5_K_M control **21.0 = 1.0345×**; nsys totals unchanged (7B 4,284 v1 + 476 v2; Qwen3 3,808 v1; 14B 5,712 v1 + 816 v2); accumulation-order tolerance class, 7B 128-token greedy identical; 10/10 bars | [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md) |
| Q4_K decode dense split-plane (D3b, #1151) | LANDED | Q4_K decode `[qs nbe*128][sc nbe*16]` sibling plane at a 32-byte row stride, one `LDG.E.ENL2.256` + one `uint4` header load per 64-element pair; bitwise; microbench 1,090.9 → **988.5 µs/token** (217.2 GB/s true), `k` 1.34×; formal GB10 primary Qwen3-0.6B Q4_K_M tg128 **382.54 → 397.64 = 1.0395×** (1.0675× llama; bar ≥1.02 PASS), 7/7 bars, identity identical, nsys 1,428 `v2_dpl` + 2,380 `r8_dpl`, zero skips; plane +214.7 MB (0.6B) / +3.12 GB (7B) / +6.41 GB (14B) / +29.6 MB (0.5B) after the shadowed-plane skip; GB10 tier gate keeps A2000 raw path (smoke 0.9983×, plane set identical); suites GB10 730/944, A2000 732/946 | [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md) |
| Decode `rms_norm_quant_pad40` one-pass fusion + hidden-dim block (#1182) | LANDED | two-phase 128-thread epilogue → one pass: 8 lanes per 32-element block, ballot-masked exact amax + exact int sum `shfl_xor` trees, width 256/384/512/640/768/896/1024 (5120 in two 640 passes); bitwise across 11 dims + n=3; microbench 57-launch replay −13..−32 % per dim; clean GB10 primary Qwen3-0.6B Q8_0 tg128 **294.16 → 298.05 = 1.0132×** (1.0218× llama; bar ≥1.005 PASS), 0.5B 1.0116×, 7B 1.0036×, 8B 1.0000×, 14B 1.0073×, zero plane skips; nsys 13,566 launches unchanged, rms family 154.60 → 106.85 µs/token; README 4 decode rows + SVG refreshed | [232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md) |
| Decode attention-output pad40 fusion into `gqa_attn_split_combine` (#1185) | LANDED | nt=1 combine epilogue writes the pad40 plane when the following `attn_output` MatMul is a pad40 decode-MMVQ consumer (`blockDim == hd`, `hd % 32 == 0`; warp = one 32-element block; exact amax + exact int sum `shfl_xor` trees; eligibility = strict direct/contiguous consumer window mirroring the dispatch arms; `MINFER_NO_DECODE_A_FUSE=1` opt-out); bitwise; microbench 0.6B 92.22 → 67.18 µs/token; clean GB10 primary Qwen3-0.6B Q8_0 tg128 298.51 → 301.40 = 1.0097× (1.0285× llama), controls 1.0010–1.0089× (7B Q8_0 supplementary 1.0010×), zero skips; nsys 13,566 → 12,614 launches (quantize 952 → 0), combine + quantize 98.44 → 69.20 µs/token; README 7 decode rows + SVG refreshed | [233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md) |
| Decode residual add fused into `rms_norm_quant_pad40` (#1189) | LANDED | one three-phase kernel (`add_rms_norm_quant_pad40`) writes `h = a + b`, has warp 0 reduce `h` exactly as the shipped producer and writes `y` + the pad40 q8 plane from `h`; a CUDA-only `FusionPass` rule (`graph/add_rms.rs`, `FusedOp::AddRmsNorm`) rewrites each decode `Add→RmsNorm` boundary in place into the two-input `Op::RmsNorm` (`[2*d,1,1,1]`, y at 0, h at `d`; the old norm slot becomes the `residual_window` `Op::View` offset `d` or the output norm's zero-offset y view, and `Op::View` joins the `MmqCache` preserve set); full-GPU CUDA decode only, prefill/CPU/partial offload unfused, builders untouched (`metal=false`); bitwise 11 hidden dims + no-q8 + n=3 + `add_rms` gates; microbench 0.6B 122.94 → 94.17 µs/token (−23.4 %), 0.5B 145.49 → 86.05 (−40.9 %); clean GB10 primary Qwen3-0.6B Q8_0 tg128 **301.31 → 304.15 = 1.0094×** (1.0395× llama), controls 0.9990–1.0256×, pp512 1.0026×, zero skips; nsys 12,614 → 10,710 launches (add 1,904 → 0, new family 1,904, rms 1,938 → 34), add + rms 149.12 → 120.76 µs/token; follow-up #1190 (`Op::FusedQKV` clears the `MmqCache`); README 7 decode rows + SVG refreshed | [234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md) |
| Keep the decode `MmqCache` plane across `Op::FusedQKV` (#1190) | LANDED | `Op::FusedQKV` joins the CUDA `MmqCache` preserve set (`src/graph/cuda_backend.rs` only; no kernel, launch site, format, op or default change; builders untouched, `metal=false`); the internal concat matmul hits the pad40 plane its pre-norm recorded, and the epilogue never reads the activation plane (f32/f16 and packed q8_0 KV safe); decode census 7B Q8_0 `quantize_q8_0_pad40` 1,904 → 986 (56 → 29/token), total 13,566 → 12,648; 7B Q4_0 13,566 → 12,648, 7B Q4_K_M 14,042 → 13,566, 14B Q4_K_M 20,638 → 19,822, 0.5B Q4_K_M 9,622 → 9,214; clean GB10 primary 7B Q8_0 tg128 31.01 → 30.94 = **0.9977×** (0.9954× llama), controls 1.0005–1.0070×, pp512 1.0041×, zero skips (non-regression floors only — e2e below noise; launch census is the bar); identities identical; test + mutation 0/1; GB10 742/956, A2000 744/958; README 6 decode rows + SVG refreshed; follow-ups #1193 (`cells` precreate) and #1194 (7B unfused-FFN SwiGLU-quant) | [235](./cuda_optimization_steps/235-fusedqkv-mmq-preserve.md) |
| Unfused-FFN decode SwiGLU producer writes the pad40 q8 plane (#1194) | LANDED | Qwen2.5-7B's `n_ff = 18944` exceeds `FusedFFN`'s `nf <= 16384` gate, so its decode FFN runs separate `ffn_gate`/`ffn_up` matmuls, a standalone two-input `Op::SwiGLU` and `ffn_down`; the `SwiGLU` node's decode (`rows == 1 && dim % 32 == 0`) arm now launches `swiglu_f32_quant_pad40` (the `swiglu_f32` body + the `quantize_q8_0_pad40` epilogue verbatim) and records the native pad40 plane against `dst`, so the following `MatMul` (in the preserve set) hits `decode_quantize_native`; `Op::SwiGLU` is not itself added to the preserve set (its own clear runs first); `MINFER_NO_DECODE_A_FUSE=1` keeps `swiglu_f32`; new launch site (202 → 203); no builder, fusion-pass, `FusedFFN`, Qwen3 or Metal change (`metal=false`); census 7B Q8_0 `quantize_q8_0_pad40` 986 → 34 (29 → 1/token), `swiglu_f32` 952 → 0 replaced by `swiglu_f32_quant_pad40` 952, total 12,648 → 11,696; 7B Q4_0 12,648 → 11,696, 7B Q4_K_M 13,566 → 12,614; FusedFFN controls 14B 19,822 / 0.5B 9,214 unchanged; clean GB10 primary 7B Q8_0 tg128 30.93 → 31.16 = **1.0074×** (1.0055× llama), controls 0.9989–1.0069×, pp512 1.0057×, zero skips (non-regression floors only — e2e below noise; launch census is the bar); identities identical; probe + graph gates, mutations M1–M3 red; GB10 744/958, A2000 746/960; README 6 decode rows + SVG refreshed | [236](./cuda_optimization_steps/236-unfused-swiglu-quant.md) |
| Host nkv regime: only the live hd128 f16 decode split-attention sibling launches (#1200) | LANDED | D3-4 L1 launched both partial kernels and let each self-gate on the device from `positions[0]`; the #862 positions plane-row hint (`max(position)+1`, equal to `nkv` at `nt == 1` causal decode) now selects a launch regime (0 dual / 1 incumbent-only below 1921 / 2 hybrid-only at or above) that `launch_gqa_attn_split_f16kv` obeys; the regime joins the captured-graph identity (`CapturedGraph::attn_regime`) and a crossing of `H4W_MIN_NKV` drops and re-captures the exec; outputs bitwise identical; no launch site added/removed (203); packed q8_0-KV launcher keeps its dual launch (follow-up #1201); census: hybrid family 952 → 0 (1,224 → 0 on 4B, 1,632 → 0 on 14B), totals Qwen3-0.6B Q8_0 10,710 → 9,758, Qwen3-0.6B Q4_K_M 11,662 → 10,710, Qwen3-4B Q4_K_M 14,926 → 13,702, Qwen2.5-7B Q8_0/Q4_0 11,696 → 10,744, 7B Q4_K_M 12,614 → 11,662, 14B 19,822 → 18,190; 0.5B (hd 64) unchanged; long-context 7,205 → 6,757 (incumbent 448 → 0); clean GB10 primary Qwen3-0.6B Q4_K_M 1.0120×, Qwen3-0.6B Q8_0 1.0091×, depth-2048 1.0072×, controls 0.9956–1.0048×, pp512 0.9956×, all 10 bars pass; identities identical incl. the 1,912-token crossing prompt; four new gates, mutations M2–M6 red; GB10 748/962, A2000 750/964; README 8 decode rows + SVG refreshed | [237](./cuda_optimization_steps/237-attn-split-live-sibling.md) |
| README decode ledger (2026-12-29) | MEASURED | 12 rows; Qwen3-4B/8B added: prefill **1.036–1.235×** llama, decode **1.095×/1.039×** (4B Q4_K_M/Q8_0) and **1.097×/0.994×** (8B Q4_K_M/Q8_0), all range-separated; Qwen3-0.6B, 7B Q5_K_M and the other rows current; the four Q4_K_M decode cells refreshed in record 228's window; Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M, Qwen2.5-7B Q4_K_M/Q8_0, Qwen3-8B Q8_0 and Qwen2.5-14B Q4_K_M decode cells refreshed in record 233's clean window (zero skips; same-window llama differs from prior windows) | [233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md), [232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md), [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md), [226](./cuda_optimization_steps/226-qwen3-4b-8b-rows.md), [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md), [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md), [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| README decode ledger (2026-12-30) | MEASURED | 12 rows; Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M, Qwen2.5-7B Q4_K_M/Q8_0, Qwen3-8B Q8_0 and Qwen2.5-14B Q4_K_M decode cells refreshed in record 234's clean window (zero skips; all eight pre-registered bars pass: primary 1.0094×, controls 0.9990–1.0256×, pp512 prefill control 1.0026×; same-window llama differs from prior windows) | [234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md), [233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md), [232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md), [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md), [226](./cuda_optimization_steps/226-qwen3-4b-8b-rows.md), [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md), [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md), [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| README decode ledger (2026-12-31) | MEASURED | Qwen3-8B Q8_0 decode refreshed from record 244 after the Q8_0 fused concat p32 plane (#1225): 28.90 → **29.37 tok/s = 1.0163× baseline / 1.0128× llama**; controls 0.9980–1.0007×; zero skips; p32 253 → 145 with the same plane bytes, pad48 253; identity identical; nsys raw 72 → 0 / p32 73 → 145 launches/token. The other eleven decode cells stay on the record-239/237 windows | [244](./cuda_optimization_steps/244-q80-concat-p32-plane.md), [239](./cuda_optimization_steps/239-packed-hybrid-regime.md), [237](./cuda_optimization_steps/237-attn-split-live-sibling.md) |
| README decode ledger (2027-01-01) | MEASURED | Qwen3-0.6B Q8_0 decode refreshed from record 245 after the fused split-attention partial+combine launch (#1228): 311.99 → **315.68 tok/s = 1.0118× baseline / 1.0485× llama**; same-binary fused vs `MINFER_NO_ATTN_FUSE=1` 1.0078×; controls 1.0022–1.0154×; zero skips; nsys partial 952 → 0, combine 952 → 0, fused 0 → 952, total 9,758 → 8,806; identity identical on both prompts. The other eleven decode cells stay on the record-244/239/237 windows | [245](./cuda_optimization_steps/245-attn-split-fused-launch.md), [244](./cuda_optimization_steps/244-q80-concat-p32-plane.md), [239](./cuda_optimization_steps/239-packed-hybrid-regime.md), [237](./cuda_optimization_steps/237-attn-split-live-sibling.md) |
| README decode ledger (2026-12-30, #1190 window) | MEASURED | 12 rows; Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M decode cells refreshed in record 235's clean window (zero skips; all seven pre-registered non-regression floors pass: primary 0.9977×, controls 1.0005–1.0070×, pp512 1.0041×; the bar was the launch census — 7B Q8_0 `quantize_q8_0_pad40` 56 → 29/token, 27 fewer launches, no other family count changed; same-window llama differs from prior windows) | [235](./cuda_optimization_steps/235-fusedqkv-mmq-preserve.md), [234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md), [233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md), [232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md), [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md), [226](./cuda_optimization_steps/226-qwen3-4b-8b-rows.md), [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md), [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md), [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| README decode ledger (2026-12-30, #1194 window) | MEASURED | 12 rows; Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M decode cells refreshed in record 236's clean window (zero skips; all seven pre-registered non-regression floors pass: primary 1.0074×, controls 0.9989–1.0069×, pp512 1.0057×; the bar was the launch census — 7B Q8_0 `quantize_q8_0_pad40` 29 → 1/token, 28 fewer launches, `swiglu_f32` 952 → 0 replaced by `swiglu_f32_quant_pad40` 952; same-window llama differs from prior windows) | [236](./cuda_optimization_steps/236-unfused-swiglu-quant.md), [235](./cuda_optimization_steps/235-fusedqkv-mmq-preserve.md), [234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md), [233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md), [232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md), [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md), [226](./cuda_optimization_steps/226-qwen3-4b-8b-rows.md), [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md), [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md), [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |
| README decode ledger (2026-12-30, #1200 window) | MEASURED | 12 rows; Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0/Q4_K_M, Qwen3-4B Q4_K_M, Qwen2.5-7B Q4_K_M/Q4_0/Q8_0 and Qwen2.5-14B Q4_K_M decode cells refreshed in record 237's clean window, plus a Qwen3-0.6B Q8_0 depth-2048 decode cell (zero skips; all ten pre-registered bars pass — gain bars 1.0120× / 1.0091× / 1.0072×, controls 0.9956–1.0048×, pp512 0.9956×; the bar was the launch census — the idle hybrid launch is gone, 28 fewer launches/token on the 28-layer models, 36 on 4B, 48 on 14B; same-window llama differs from prior windows) | [237](./cuda_optimization_steps/237-attn-split-live-sibling.md), [236](./cuda_optimization_steps/236-unfused-swiglu-quant.md), [235](./cuda_optimization_steps/235-fusedqkv-mmq-preserve.md), [234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md), [233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md), [232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md), [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md), [226](./cuda_optimization_steps/226-qwen3-4b-8b-rows.md), [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md), [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md), [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md) |

**Falsified or closed — do not spend the next session re-testing these without a new mechanism:**

- **D3a 4-warp attention rewrite** (record 68) and **D3-6 grouped-query attention (GQA) q-head-batched attention** (record 71):
  all gates green, wall flat or worse. D3-6 cut L2 sector traffic 4.5× and was −1.6 % slower: the
  re-read was hidden under the latency roofline.
- **D4-3 attention structure rewrite** (record 75): missed its pre-registered bar. The "4.9× llama
  attention" target was a llama-bench artifact (ncu showed its bench fattn-vec covered only ~8 % of KV
  rows). The honest llama attention target is ~1.9×, not 4.9×.
- **D4-4 L2 PDL and L3 fused gate+up+SwiGLU** (record 76): PDL −1.8/−2.6 %; fused FFN +28 % slower.
- **D5 speculative decoding** (record [83](./cuda_optimization_steps/83-d5-r-stage1-spec-loop.md),
  record 81 §4.3): the batched verify path has no amortization at nt 2–8 on GB10; D5 closed. Speculative
  numbers remain in README as dated campaign links, not a decode lever.
- **q4_0 p32 split plane** (record 104) and **ATTN_SPLITS sweeps** (record 65): measured no gain.
- **Global `MINFER_MMVQ_V1=1`**: q5_K at id 3584 wins, q4_K at large shapes loses, Qwen3 Q4_K_M is
  flat: a per-type/shape selector, never a global flip.
- **Prefetch/occupancy axes** (D4-2, record [74](./cuda_optimization_steps/74-d4-2-b0-correctness-fix.md)):
  bitwise variants did not move the 14B wall; B0 fixed a latent dispatch correctness bug and is the
  reason later 7B numbers are re-anchored.

## 4. The 2026-12-22 gate probe

Record [205](./cuda_optimization_steps/205-decode-gate-probe.md) is the evidence; this is the reading.
It **landed in record [209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md)**: the formal
5-round window confirmed the direction on Q8_0/Q5_K/Q6_K and rejected a global Q4_K floor on A2000
(−8.2 %, so Q4_K is tier-aware). A scratch worktree off `31766d2` lowered **only** the nt==1 gates in
[`src/cuda/methods/dispatch.rs`](../src/cuda/methods/dispatch.rs):

| gate | before | probe | newly MMVQ |
|---|---:|---:|---|
| Q4_K nt==1 | `id >= 2048` | `id >= 256` | Qwen3-0.6B q/k/gate/up (id 1024) |
| Q8_0 nt==1 | `id >= 2048` | `id >= 256` | Qwen3-0.6B q/k/v/gate/up + tied lm_head (id 1024); 0.5B output/attn_v (id 896) |
| Q5_K nt==1 | `od*id >= 24M` | `od*id >= 100k` | 7B Q5_K_M attn_q/o (12.85 M), attn_k (1.84 M) |
| Q6_K nt==1 | `od*id >= 4M` | `od*id >= 100k` | Qwen3-0.6B attn_v (1.05 M), ffn_down (3.15 M); 7B attn_v (1.84 M); 0.5B attn_v (0.11 M) |

It built release CUDA and ran `minfer bench -p 0 -n 128 --n-ctx 4096 -r 3` (f16 KV, default env); the
baseline is record 204 (5 alternating rounds × 3 reps), the probe is a single 3-rep run. **No
correctness, tolerance, argmax or greedy gates were run; this is direction-only, not a landing.**

<figure class="book-figure">{{#include figures/151-dcp-gate-probe.svg}}</figure>

*Figure 151.2 - the 2026-12-22 gate probe: lowering only the nt==1 shape gates moves the four behind rows 5-13 % toward parity, while the two controls move by at most 0.8 % (window drift). Direction-only; not correctness-validated.*

| model | baseline | probe | delta | vs llama before → after |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 273.35 | **309.89** | +13.4 % | 0.764× → **0.866×** |
| Qwen3-0.6B Q8_0 | 253.67 | **279.88** | +10.3 % | 0.891× → **0.983×** |
| Qwen2.5-0.5B Q4_K_M | 338.92 | **355.59** | +4.9 % | 0.882× → **0.925×** |
| Qwen2.5-7B Q5_K_M | 35.20 | **39.33** | +11.7 % | 0.867× → **0.969×** |
| control: Qwen2.5-7B Q4_K_M | 52.97 | 53.38 | +0.8 % | 1.137× → 1.146× |
| control: Qwen2.5-14B Q4_K_M | 25.32 | 25.42 | +0.4 % | 1.066× → 1.070× |

Attribution and cross-checks:

- **Qwen3 Q8_0 and 0.5B changed only the Q8_0 gate**, so their +10.3 % / +4.9 % are the cleanest
  attribution. Qwen3 Q4_K_M changed Q4_K + Q6_K; 7B Q5_K_M changed Q5_K + Q6_K and then improved
  **+8.4 % more** with `MINFER_MMVQ_V1=1` (42.64 = 1.051× llama), while Qwen3 Q4_K_M stayed flat
  (308.67) and 7B Q4_K_M preferred v2 (50.20 vs 53.38).
- **Controls** show +0.4 % (14B, pure window drift) and +0.8 % (7B Q4_K_M, which also had attn_v moved
  by the Q6_K gate). The four gaps are outside that drift; the probe's absolute numbers are not a
  substitute for a 5-round fixture.
- **p32 planes** on Qwen3 Q8_0: `MINFER_NO_Q80_P32=1` reads 277.41 vs 279.88 with p32, which is
  +0.9 % for +~1.2 GB of planes. That is a memory policy choice, not a decode first-order lever.
- **Why Qwen3 Q4_K_M reached 0.987× → 0.990× (records 215/216/217)**: the levers named in the probe
  have landed — (a) #1108's shape table removed the 16–32/256 active-lane wall at id 1024 (Q4_K
  half-warp r8 at `od >= 2048`, Q6_K dpl 64/128-thread blocks); (b) #1109's mixed-quant QKV epilogue
  folds the per-head Q/K norm + RoPE + store (633 → 549 launches/token, −64.7 µs/token on the
  replaced group); and (c) #1135's concat epilogue folds the 14 homogeneous layers' tail and preserves
  the pre-norm `MmqCache` plane (549 → 507 launches/token, +1.21 %; record 217). Qwen3 Q8_0 moved
  **0.965× → 0.972×** with the same #1135 lever (563 → 479 launches/token, +1.98 %). Its small-id Q8_0
  kernels already run at ~95 % of the measured DRAM ceiling, so the remaining gap is fixed work, not
  MMVQ geometry or launch gaps. It consists of **84 `f32_bits_to_i32` launches/token** (≈ 67 µs/token kernel time,
  [#1142](https://github.com/yusiwen/minfer/issues/1142)), 28 attention-output `quantize_q8_0_pad40`
  launches/token, and the epilogue/attention kernels (record 217 §3).
- **Why 0.5B now reaches 0.992× A/B / 0.993× README (#1111, record 214)**: the Q5_0 tensors
  (165.1 MiB/token, all id 896) joined MMVQ with the r8 one-warp-per-row geometry; Q5_0 kernel time
  fell 2.27 → 1.72 ms and the token went 361.7 → 400.8 tok/s (396.9 in the README refresh). The
  residual is the Q8_0 small-id path (28.3 % of kernel time, #1108), standalone activation quantize
  (~2.1 %), and f16 hd64 attention. Since [record 221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md)
  **#851 landed** the four-cell f16/f32 body, and in its formal window the 0.5B depth-2048
  `q8_0/f16` latency ratio moved from 0.964× (baseline) to **1.018×** (candidate): q8_0 is now
  1.8 % slower than f16 there.
- **Why 7B Q5_K_M reaches 0.969× / 1.051×**: gates removed the attn fallback. Then q5_K v2's 56/256
  active lanes at id 3584 and its shared-`qh` re-reads make v1 (112 lanes) +8.4 % faster. A per-shape
  selector or a q5_K-specific layout is #1110; do not flip v1 globally. *(2026-12-28 correction:
  the `qh` attribution was inaccurate — the v2 pair kernel reads the qh plane once per pair chunk,
  128 B per super-block against v1's 256 B, so the measured v2 deficit at `id <= 8192` is the
  under-filled block, not qh traffic. The selector landed as #1110:
  `q5k_decode_uses_v1` (`src/cuda/methods/dispatch.rs:259`) routes q5_K to v1 for partial tails and
  `id <= 8192`, v2 above; 7B `ffn_down` id 18944 stays v2; q4_K/q6_K are unchanged;
  `MINFER_MMVQ_V1=1` still forces v1 where the shared `mmvq_v2` gate applies.)*

The probe's nsys, at the kernel-time level, shows the post-gate mix. Qwen3 Q4_K_M is q4_K 43.3 % + q6_K
35.0 % = 78.3 % weight MMVQ, attention ~4.4 %, and the rest ~17.3 %; Qwen3 Q8_0 is q8_0 MMVQ 81.4 %,
attention ~3.9 %, and the rest ~14.7 %. Q4_K_M carries `rope_f32` + `store_kv_f16` (56 instances each)
that Q8_0 does not. That is consistent with the unfused mixed-quant chain and was a
several-percent-class item. The
launch census in record 216 §4.3 quantified it: **633 → 549 launches/token** (−84 vs master, −154 vs
`MINFER_NO_FUSE_QKV=1`) and a −64.7 µs/token replaced-group kernel time. Record 217 then folded the
remaining concat tail: Q4_K_M is **507/token** and Q8_0 **479/token**, and the replaced kernels saved
~30.8 / ~67.5 µs/token (matching the wall deltas). The 0.990×/0.972× rows are fixed-cost-bound, not
launch-gap-bound. Record 218 then memoized the positions/cells conversion: 84 → **4.00**
launches/token, Q4_K_M 507 → **427** and Q8_0 479 → **399** launches/token, with ~64–69 µs/token of
`f32_bits_to_i32` kernel time removed. The wall moved **+2.33 %** (Q4_K_M, 1.020× llama) and **+1.77 %**
(Q8_0, 0.990× llama; 0.23 points short of its ≥1.02 bar).

## 5. What is left

Ranked by measured evidence and independence. The bars below are proposals for the tickets; they are
not measurements and must be re-registered in each ticket before implementation.

| front | issue | why it is next | proposed bar (to register) |
|---|---|---|---|
| Re-evaluate nt==1 MMVQ shape gates — **LANDED in [record 209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md)** | [#1107](https://github.com/yusiwen/minfer/issues/1107) | largest measured gain; additive; Qwen3 Q8_0 → 0.983× and 7B Q5_K_M → 0.969× in the probe; formal gains all pass, 3 ratio bars missed (window drift, recorded), Q4_K tier-aware | Qwen3 Q8_0 ≥0.95×, Qwen3 Q4_K_M ≥0.85×, 0.5B ≥0.90×, 7B Q5_K_M ≥0.95×; no 7B/14B regressions; tolerance/argmax/greedy package (formal: ratio misses recorded; Qwen3 Q8_0 margin gate classified as tolerance-class exception) |
| Small/medium-id MMVQ geometry (row-per-warp / rows-per-block, shape table) — **LANDED in [record 215](./cuda_optimization_steps/215-small-id-mmvq-shape-table.md)** | [#1108](https://github.com/yusiwen/minfer/issues/1108) | removes the 16–112/256 active-lane wall that gates expose; Qwen3 Q4KM/Q8_0 and 0.5B residual | kernel ≥1.5× current small-id MMVQ; Qwen3 Q4_K_M ≥0.95×, Qwen3 Q8_0 ≥1.00×, 0.5B ≥0.95×; controls unchanged (formal: Q4_K_M 1.132×/0.962×, Q8_0 1.0014× unchanged; Q8_0 ≥1.00× deferred to #1135) |
| Qwen3 mixed-quant QK-norm+RoPE+store epilogue — **LANDED in [record 216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md)** | [#1109](https://github.com/yusiwen/minfer/issues/1109) | Qwen3 Q4_K_M's gap vs Qwen3 Q8_0; 14 mixed layers (not 28); corrected bar ≥60 fewer/token vs master / ≥100 vs no-fuse; bitwise-friendly | Qwen3 Q4_K_M ≥0.90× after #1107/#1108; launch count ≥60 fewer/token vs master; Q8_0/prefill/7B/14B ≥0.99 (formal: 0.9747× llama, 5/5 bars; −84/token vs master, −154 vs no-fuse) |
| Qwen3 Q8_0 homogeneous `FusedQkvNorm` epilogue + concat `MmqCache` preserve — **LANDED (partial) in [record 217](./cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md)** | [#1135](https://github.com/yusiwen/minfer/issues/1135) | Qwen3 Q8_0 decode 0.965× (record 216); its small-id Q8_0 kernels are at ~95 % of the DRAM ceiling; the concat epilogue cut Q8_0 563 → 479 and Q4_K_M 549 → 507 launches/token (bitwise), moving the rows to **0.972× / 0.990×**; primary Q8_0 bars missed (1.0198× baseline, 0.9719× llama), Q4_K_M gain bar 1.0121× passed | primary bar remains: Qwen3 Q8_0 ≥1.00× llama; remaining gap is fixed work — after #1142: attention-output quantize (28/token), split-collapse, epilogue geometry; controls unchanged; bitwise |
| Per-input positions/cells i32 conversion memo — **LANDED (partial) in [record 218](./cuda_optimization_steps/218-positions-cells-i32-memo.md)** | [#1142](https://github.com/yusiwen/minfer/issues/1142) | `f32_bits_to_i32` was 84 launches/token (≈ 67–72 µs/token) on both Qwen3 rows; D3-7 once cut 14B 239.6 → 1.2 launches/step but shared one scratch, removed in `4c52802`; per-input scratch made a safe memo possible | 84 → ≤4 launches/token; 0.6B step ≥1.02× baseline; bitwise; windowed/prefill/capture/replay tests; docs drift #1141 — **MET at 4.00/token and −80 launches/token; Q4_K_M 1.0233× PASS; Q8_0 1.0177× MISS; controls/identity pass** |
| Q4_K `od=1024` geometry — **MEASURED NEGATIVE in [record 220](./cuda_optimization_steps/220-q4k-decode-geometry-negative.md)**; layout follow-up [#1151](https://github.com/yusiwen/minfer/issues/1151) **LANDED in [record 228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md)** | [#1143](https://github.com/yusiwen/minfer/issues/1143) | Q4_K `od=1024` group (k/o/mixed down, 56 launches) runs 183–185 GB/s true (193–194 record-215 accounting) vs Q6_K ~235 GB/s; half-warp r8 has too few blocks at `od=1024` (64 < 48 SMs); all geometry directions measured and rejected (only k gains 1.23×, group still ~191 GB/s, e2e ≈ 1.005×) | Q4_K group ≥220 GB/s and/or total ≥220 GB/s, e2e ≥1.02 — **MISSED; no code landed, existing path kept**; dense split layout (32B qs, `LDG.256`) moved to #1151 |
| Decode `rms_norm_quant_pad40` one-pass fusion + hidden-dim block — **LANDED in [record 232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md)** | [#1182](https://github.com/yusiwen/minfer/issues/1182) | largest non-weight family in the Qwen3-0.6B Q8_0 census (57 launches/token, 149.24 µs/token = 4.6 %): the two-phase 128-thread body left 96/128 threads idle at hidden 1024 and re-read y; one pass with 8 lanes/block and a hidden-size block width | primary ≥1.005× baseline and controls ≥0.995× — **MET (1.0132×; controls 1.0000–1.0116×); nsys rms 154.60 → 106.85 µs/token, launches unchanged; bitwise** |
| Decode attention-output pad40 fusion into `gqa_attn_split_combine` — **LANDED in [record 233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md)** | [#1185](https://github.com/yusiwen/minfer/issues/1185) | The nt=1 decode combine wrote only the f32 `o` row, so every layer's `attn_output` MatMul missed the `MmqCache` and launched a standalone `quantize_q8_0_pad40` (28 launches/token on Qwen3-0.6B Q8_0). The combine epilogue now also writes the pad40 plane (warp = one 32-element block, exact amax + exact int sum trees, element-local rintf/clamp), records it in the `MmqCache`, and the following MatMul hits it; bitwise across 7 (nh, hd, KV-layout) cases and both greedy identities. Microbench 0.6B 92.22 → 67.18 µs/token; clean GB10 primary tg128 298.51 → 301.40 tok/s = **1.0097× baseline / 1.0285× llama**; controls 1.0010–1.0089×; nsys 13,566 → **12,614** launches, `quantize_q8_0_pad40` 952 → **0**, combine + quantize 98.44 → **69.20 µs/token**; pre-registered bars — **MET except the 7B Q8_0 control (0.9859× main-window miss on an outlier baseline arm; clean-window recheck 1.0052× PASS); primary ≥1.005, other controls ≥0.995, census < 99.5 µs/token, bitwise; zero skips** |
| Decode residual add fused into `rms_norm_quant_pad40` — **LANDED in [record 234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md)** | [#1189](https://github.com/yusiwen/minfer/issues/1189) | The decode loop runs 56 `add_f32` launches + 56 `rms_norm_quant_pad40` launches per token (2 residual boundaries per layer; 48/56/72/56/72/96 for Qwen2.5-0.5B / Qwen3-0.6B,4B / Qwen2.5-7B / Qwen3-8B / Qwen2.5-14B). One launch writes `h = a + b` (same expression as `add_f32`), has warp 0 reduce `h` exactly as the shipped producer, and writes `y` + the pad40 plane from `h`; a CUDA-only `FusionPass` rule (`graph/add_rms.rs`, `FusedOp::AddRmsNorm`) rewrites each decode `Add → RmsNorm` boundary in place into the two-input `Op::RmsNorm` (`[2*d,1,1,1]`: y at 0, h at `d`; the old norm slot becomes the residual window or the output norm's zero-offset y view, and `Op::View` joins the CUDA `MmqCache` preserve set); full-GPU CUDA decode where the whole stack is on CUDA; prefill/CPU/partial offload keep the unfused pair; builders untouched (`metal=false`). Bitwise across 11 hidden dims (64..5120) + no-q8 + n=3 + both `add_rms` gates; microbench 0.6B 122.94 → 94.17 µs/token, 0.5B 145.49 → 86.05, 4B/7B/8B/14B all faster; clean GB10 primary tg128 301.31 → 304.15 tok/s = **1.0094× baseline / 1.0395× llama**; controls 0.9990–1.0256×; pp512 control 1.0026×; nsys 12,614 → **10,710** launches (`add_f32` 1,904 → 0, `add_rms_norm_quant_pad40` 1,904, `rms_norm_quant_pad40` 1,938 → 34), add + rms 149.12 → **120.76 µs/token**; pre-registered bars — **all eight MET** (primary ≥1.005, six controls ≥0.995, pp512 ≥0.995, bitwise); zero skips; follow-up [#1190](https://github.com/yusiwen/minfer/issues/1190) (`Op::FusedQKV` clears the `MmqCache`) |
| Keep the decode `MmqCache` plane across `Op::FusedQKV` — **LANDED in [record 235](./cuda_optimization_steps/235-fusedqkv-mmq-preserve.md)** | [#1190](https://github.com/yusiwen/minfer/issues/1190) | Qwen2's homogeneous-QKV decode spine cleared the `MmqCache` its pre-norm had just recorded, so the internal concat matmul paid a standalone `quantize_q8_0_pad40` per layer. `Op::FusedQKV` now joins the preserve set (`src/graph/cuda_backend.rs` only): the concat matmul is the unfused chain's single QKV MatMul and hits the plane; its epilogue never reads the activation plane (f32/f16 + packed q8_0 KV safe); the next Attn/KvcacheLoad clears as before. Census: 7B Q8_0 `quantize_q8_0_pad40` 1,904 → **986** (56 → 29/token), total 13,566 → **12,648**; 7B Q4_0 56 → 29, 7B Q4_K_M 42 → 28, 14B Q4_K_M 24 → 0, 0.5B Q4_K_M 12 → 0; every other family unchanged. Clean GB10 primary 7B Q8_0 tg128 31.01 → 30.94 = 0.9977× (0.9954× llama); controls 1.0005–1.0070×; pp512 1.0041×; all 7 non-regression floors PASS; identities identical; new test `fused_qkv_preserves_the_pre_norm_plane` + mutation 0/1; GB10 742/956, A2000 744/958; README 6 decode rows + SVG; follow-ups [#1193](https://github.com/yusiwen/minfer/issues/1193) (Qwen2 `cells` precreate) and [#1194](https://github.com/yusiwen/minfer/issues/1194) (7B unfused-FFN SwiGLU-quant) |
| Unfused-FFN decode SwiGLU producer writes the pad40 q8 plane — **LANDED in [record 236](./cuda_optimization_steps/236-unfused-swiglu-quant.md)** | [#1194](https://github.com/yusiwen/minfer/issues/1194) | Qwen2.5-7B's `n_ff = 18944` exceeds `FusedFFN`'s `nf <= 16384` gate, so its decode FFN is separate `ffn_gate`/`ffn_up` matmuls + a standalone two-input `Op::SwiGLU` + `ffn_down`; the `SwiGLU` node wrote no pad40 plane, so `ffn_down` missed the `MmqCache` and launched a standalone `quantize_q8_0_pad40` per layer (28/token). The decode unfused arm now runs `swiglu_f32_quant_pad40` (one launch writes `dst = silu(gate)*up` + the pad40 plane, records it against `dst`; the following `MatMul` hits it; `Op::SwiGLU` needs no preserve-set entry because its own clear runs first); `MINFER_NO_DECODE_A_FUSE=1` keeps `swiglu_f32`; no builder/`FusedFFN`/Qwen3/Metal change. Census: 7B Q8_0/Q4_0 `quantize_q8_0_pad40` 29 → **1**/token, 7B Q4_K_M 28 → **0**/token, totals 12,648 → **11,696** and 13,566 → **12,614**; FusedFFN controls unchanged (14B 19,822, 0.5B 9,214); `swiglu_f32` 952 → 0 replaced by the fused producer 952. Clean GB10 primary 7B Q8_0 tg128 30.93 → 31.16 = 1.0074× (1.0055× llama); controls 0.9989–1.0069×; pp512 1.0057×; all 7 non-regression floors PASS; identities identical; probe + graph gates, mutations M1–M3 red; GB10 744/958, A2000 746/960; README 6 decode rows + SVG |
| Host nkv regime: only the live hd128 f16 decode split-attention sibling launches — **LANDED in [record 237](./cuda_optimization_steps/237-attn-split-live-sibling.md)** | [#1200](https://github.com/yusiwen/minfer/issues/1200) | D3-4 L1's dual dispatch launched both partial kernels per layer and let each self-gate on the device (`rpw >= 16`, nkv >= 1921), so one launch per layer was always idle (27.5 µs/token at Qwen3-0.6B Q8_0, 33 µs/token at 7B, 68 µs/token at 14B). The host knows `nkv` at `nt == 1` causal decode from the #862 positions plane-row hint, so the backend now passes a regime (0 dual / 1 incumbent-only / 2 hybrid-only) and the f16 launcher skips the dead sibling; the regime is part of the captured-graph identity, so a capture re-arms at 1921 in both directions; bitwise identical outputs; packed q8_0-KV launcher keeps the dual launch (#1201). Census: hybrid family 952 → **0** (1,224 → 0 on 4B, 1,632 → 0 on 14B), f16 incumbent unchanged, totals 10,710 → **9,758** (0.6B Q8_0), 11,662 → **10,710** (0.6B Q4_K_M), 14,926 → **13,702** (4B Q4_K_M), 11,696 → **10,744** (7B Q8_0/Q4_0), 12,614 → **11,662** (7B Q4_K_M), 19,822 → **18,190** (14B), 0.5B unchanged; long-context 7,205 → **6,757** (incumbent 448 → 0). Clean GB10 primary Qwen3-0.6B Q4_K_M 1.0120× and Qwen3-0.6B Q8_0 1.0091×, depth-2048 1.0072×; controls 0.9956–1.0048×; pp512 0.9956×; all 10 bars PASS; identities identical incl. the 1,912-token crossing prompt; three gates, mutations M2–M6 red; GB10 748/962, A2000 750/964; README 8 decode rows + SVG |
| Q5_K decode v1/v2 shape table — **LANDED in [record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)** | [#1110](https://github.com/yusiwen/minfer/issues/1110) | 7B Q5_K_M was the remaining 7B gap; the probe's global-V1 run measured +8.4 % at id 3584, and the formal node trace measured 1.045–1.167× per launch at 7B id=3584 shapes and 1.169–1.301× at Qwen3-0.6B ids 1024–3072; the 7B homogeneous-layer `ffn_down` shape `(od=3584, id=18944)` stays v2 (1.9 % probe win, unchanged in the formal window) | 7B Q5_K_M tg128 candidate/baseline ≥ 1.05 and candidate/llama ≥ 1.00; Qwen3-0.6B Q5_K_M tg128 candidate/baseline ≥ 1.05; controls candidate/baseline ≥ 0.99 (7B/14B/0.5B Q4_K_M, Qwen3 Q6_K/Q8_0, 7B Q5_K_M pp2048, 14B Q5_K_M); tolerance class (not bitwise) — **MET: 7B 43.8 = 1.0896× / 1.0242× llama; Qwen3 Q5_K_M 1.1362×; 14B control 1.0345×; 10/10 bars** |
| Q5_0 decode MMVQ / small-id path — **LANDED in [record 214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md)** | [#1111](https://github.com/yusiwen/minfer/issues/1111) | 0.5B's q5_0 tensors had no MMVQ; raw 22-B + r8 geometry; 0.5B now 0.992× llama, Q5_0 stream ~202 GB/s | 0.5B Q4_K_M ≥0.95×; Q5_0 kernel bandwidth ≥180 GB/s; tolerance package (MET) |
| hd-64 f16/f32 decode attention — **LANDED in [record 221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md)** | [#851](https://github.com/yusiwen/minfer/issues/851) | 0.5B f16 KV ran 16 idle lanes; four cells per warp + shared-weight combine: f16 attention 21.06–21.18 → 14.37–14.40 µs/layer; depth-2048 step 349.9 → 371.1 tok/s = **1.0606× baseline / 0.9609× llama**; empty-KV row flat 1.0053×; f32 KV 1.0805×; q8_0 KV 1.0040×; 12/12 bars; tolerance class (max\|Δlogit\| 0.4898, greedy identical); verify/map-window bitwise | f16 attention ≤14.6 µs/layer; 0.5B depth-2048 step ≥1.02 baseline and ≥0.93 llama; controls ≥0.99 — **MET** |
| hd-128 packed decode hybrid geometry — **LANDED in [record 222](./cuda_optimization_steps/222-hd128-packed-hybrid.md)** | [#848](https://github.com/yusiwen/minfer/issues/848) | At hd 128 the packed q8_0 arm ran the 1-warp body against f16's 4-warp hybrid; the packed sibling keeps the same rpw >= 16 geometry (dp4a/wide/convert variants); packed hybrid 27.5 µs/layer vs f16 hybrid 39.4 µs; depth-2048 decode 218.57 → 239.28 tok/s = 1.0948× baseline; q8_0/f16 throughput 0.9758× → 1.0666×; prefill unchanged; kernel 44.5 → 30.6 µs/layer; tolerance class 0.506/greedy identical; 12/12 bars | depth-2048 q8_0 decode ≥1.02×; q8_0/f16 throughput ≥0.99×; kernel ≤41.0 µs/layer; controls ≥0.99 — **MET** |
| q8_0 KV auto-selection policy — **DECIDED in [record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md)** | [#849](https://github.com/yusiwen/minfer/issues/849) | Both decode columns measured: hd 64 q8_0/f16 1.018× latency (f16 ahead, records 112/221) and hd 128 0.9376× (q8_0 ahead, record 222); prefill 1.01–1.05× latency; Metal 1.00–1.07× slower after #844 (record 113); regions 1.88× smaller. Decision: q8_0 stays an explicit opt-in — the auto policy never selects it; pinned by the never-`Q8_0` assertion over 3 devices × 5 shapes; policy written in `auto_device_format`, `KV-CACHE-DESIGN.md` §3, `SUPPORT-MATRIX.md`, `USAGE.md` and walkthrough 03/14 | q8_0 stays opt-in (option 1): no default change, no ADR; reject an auto arm until a device/class-keyed policy is pre-registered and measured — **MET** |
| Cross-GPU decode/prefill parity | #1069 → [#1170](https://github.com/yusiwen/minfer/issues/1170) → **CLOSED in [record 240](./cuda_optimization_steps/240-a2000-prefill-bt-wide-negative.md)** (accepted/redirected to [#1209](https://github.com/yusiwen/minfer/issues/1209)); #1070 closed; #1071 closed (record 227) | A2000/Turing are separate cards with different ceilings; GB10 conclusions do not transfer. Measured: A2000 7B default 0.9275×/0.8884×/0.8947× llama on current master (raw-NB BT instructions/L2; accepted), the wide 128×128 arm 0.644×/0.586× (negative), 0.6B control 1.127×; Turing prefill attention-dominated (accepted f16 fallback), decode 0.889× | per-card fixtures `1069-a2000.toml`, `1071-turing.toml`, `1170-a2000.toml`; records 227, 240 |
| Q8_0 fused concat decode plane — **LANDED in [record 244](./cuda_optimization_steps/244-q80-concat-p32-plane.md)** | [#1225](https://github.com/yusiwen/minfer/issues/1225) | The README's only behind decode row (Qwen3-8B Q8_0 0.994×): 60% of its streamed bytes (the 36 QKV + 36 FFN concat copies, 4.53 B of 7.57 B) ran the raw Q8_0 kernel because `register_cuda_concat_weight` gave planes only to Q6_K/Q4_K, while 180 source p32 planes were built and never read. The shared concat-shadow helper now serves `q4k_dpl` and `q80_p32`; the concat gets its plane and the sources skip theirs (p32 253 → 145, same bytes). Formal GB10: 28.90 → 29.37 tok/s = 1.0163× baseline / 1.0128× llama; controls 0.9980–1.0007×; raw 72 → 0, p32 73 → 145/token; identity identical; zero skips | primary ≥1.01/≥1.00 and five controls ≥0.995 — **7/7 MET**; one unit + two CUDA tests; A2000 derived +3; record 244 |
| Fused hd-128 f16 decode split attention partial+combine — **LANDED in [record 245](./cuda_optimization_steps/245-attn-split-fused-launch.md)** | [#1228](https://github.com/yusiwen/minfer/issues/1228) | Qwen3-0.6B Q8_0's f16 hd-128 causal decode attention still ran the partial + combine pair, 28 + 28 launches/token, after #1200 removed the idle hybrid sibling and #1185 folded the pad40 quantize into the combine. The 32 split partials (16.9 KB per head) fit in shared memory, so one 1024-thread block per head writes them and runs the same combine body in one launch. | primary ≥1.006 + same-binary ≥1.004 on GB10/A2000, controls ≥0.995, candidate/llama ≥1.00, identity, 28 fewer launches/token — **14/14 MET**; GB10 756/0/23 (970/0/64), A2000 758/0/24 (972/0/65); record 245 |

**Ordering and stacking.** #1107 is the common base for the small-model rows. On top of it, #1111 landed the q5_0
path (record 214), #1108 the general geometry lever for Q8_0/Q4_K/Q6_K (record 215), #1109 the
Qwen3 mixed-QKV epilogue (record 216), #1135 the concat epilogue (record 217; partial — primary
bars missed), #1142 the positions/cells memo (record 218; partial — Q4_K_M bar passed, Q8_0
missed by 0.23 points) and #1110 the q5_K v1/v2 shape table ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md); 7B Q5_K_M
1.024× llama, Qwen3 Q5_K_M 1.136× baseline, 14B control 1.035×). #851 landed the hd-64 f16/f32 attention body ([record 221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md);
0.5B depth-2048 decode 1.061× baseline / 0.961× llama, empty-KV row flat), #848 the hd-128 packed hybrid ([record 222](./cuda_optimization_steps/222-hd128-packed-hybrid.md);
depth-2048 decode 1.095× baseline, q8_0/f16 ratio 0.976× → 1.067×, prefill unchanged), and #849 decided the q8_0
policy ([record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md); opt-in stands, no auto arm). #1143's geometry microbench was measured negative
([record 220](./cuda_optimization_steps/220-q4k-decode-geometry-negative.md); no code landed, existing path kept), and its
#1151 landed the dense split layout in [record 228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md)
(bitwise, GB10 tier gate). #1182 fused the decode `rms_norm_quant_pad40` epilogue and sized its block to the
hidden dim ([record 232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md); 1.0132× primary).
**No open committed front remains** (2027-01-01, records 240, 244 and 245). The Qwen3-8B Q8_0 row's
0.994× decode gap is closed in [record 244](./cuda_optimization_steps/244-q80-concat-p32-plane.md)
(Q8_0 fused concat p32 plane, #1225: 29.37 tok/s = 1.0128× llama, 1.0163× baseline; p32
253 → 145 with the same bytes; raw kernel 72 → 0/token). The Qwen3-0.6B Q8_0 gap on
**#1135/#1142** is closed (record 239's clean window: Q8_0 tg128 304.94 vs 290.84 = **1.0485×
llama**, Q4_K_M 413.21 vs 364.48 = **1.1337×**; both tickets closed), and record 245 refreshed the
Q8_0 decode cell after #1228's fused split-attention launch (1.0485× llama, same-binary 1.0078×).
The A2000 7B default-prefill
residual is **accepted** (record 240: 0.9275× / 0.8884× / 0.8947× llama; the existing wide 128×128
kernel measured 0.644× / 0.586×, negative). Its kernel campaign was redirected to
**[#1209](https://github.com/yusiwen/minfer/issues/1209)**. #1179 (MacBook-gate classifier) is
closed in [record 241](./cuda_optimization_steps/241-metal-trigger-model-graph-tests.md): the
trigger narrows to the documented `src/models/*/graph.rs` list. That unblocked #1157, landed in
[record 242](./cuda_optimization_steps/242-c4-packed-kv-pre-divergence-window.md) (the C4 packed-KV
tolerance gate compares pre-divergence logits; test-only). #1197 (Repoint-pins object-availability
gap) is closed in [record 243](./cuda_optimization_steps/243-repoint-pins-fetch-pr-heads.md): the
workflow fetches `refs/pull/*/head` and an unresolved pin now names its case. Remaining open items
are non-decode or blocked: #1193 (Qwen2 `cells`
precreate, blocked by #678), #1151's `od = 1024` residual, #1149 (RoPE cos/sin candidate),
#1153/#856 (Metal), #1112 (TMA). Do not mix levers in one PR: each needs its own per-gate/per-shape
A/B and tolerance package, and a combined probe cannot attribute which lever met which bar.

**What would change the plan.** A per-gate A/B that misses its bar on one shape (the historical 24M/4M
crossover is real) narrows that gate rather than abandoning the family. A small-id geometry that
cannot beat the f32 fallback on a shape keeps that shape's gate. A Qwen3 epilogue that measures
~1–2 % is worth landing only as a bitwise launch reduction, not as a ratio-target closer: record 217
shows #1135 cut 84 launches/token but moved Q8_0 only +1.98 %, because a captured CUDA Graph pays kernel
time, not a per-launch host gap. Record 218 then showed #1142's 80 conversions/token are worth
~60 µs/token = +1.77 % on Q8_0 and +2.33 % on Q4_K_M, again edge-of-magnitude for a 2 % bar, so the
remaining 1.00× target needs the next fixed-work items.
The landed 7B Q5_K_M selector (#1110, [record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)) closes the q5_K kernel question without a
new layout: both registered 7B bars hold (43.8 tok/s = 1.0896× baseline / 1.0242× llama).

## 6. Tickets and records

**Open tickets relevant to decode** (as of 2026-12-29; #1107 landed in record 209, #1111 in
[214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md), #1108 in
[215](./cuda_optimization_steps/215-small-id-mmvq-shape-table.md), #1109 in
[216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md), #1135 partial in
[217](./cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md), #1142 partial in
[218](./cuda_optimization_steps/218-positions-cells-i32-memo.md), #1110 in [219](./cuda_optimization_steps/219-q5k-decode-shape-table.md), #1143 measured negative in
[220](./cuda_optimization_steps/220-q4k-decode-geometry-negative.md), #851 in [221](./cuda_optimization_steps/221-hd64-elem-4cell-attention.md), #848 in [222](./cuda_optimization_steps/222-hd128-packed-hybrid.md), #849 in [223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md), #1133 in [224](./cuda_optimization_steps/224-optional-plane-skip-visibility.md)), #1151 in [228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md): #1135 (Qwen3 Q8_0 remaining
gap after record 217; closed 2026-12-30: Q8_0 tg128 1.0485× llama in record 239's window), #1142 (remaining Q8_0 gap after record 218; closed 2026-12-30 on the same evidence); #1185 closed (record 233); #1189 closed (record 234); #1190 closed (record 235 — `Op::FusedQKV` keeps the `MmqCache` plane: 27 fewer `quantize_q8_0_pad40` launches/token on 7B Q8_0); #1194 closed (record 236 — the unfused-FFN decode SwiGLU producer writes the pad40 plane: 28 fewer `quantize_q8_0_pad40` launches/token on 7B Q8_0/Q4_0, 28 → 0 on 7B Q4_K_M); #1200 closed (record 237 — host nkv regime: the idle hd-128 f16 decode split-attention sibling no longer launches, 28 fewer launches/token at 0.6B/7B, 36 at 4B, 48 at 14B); #1201 closed (record 239 — the packed q8_0-KV launcher's idle sibling: 952 → 0 hybrid launches, totals 13,566 → 12,614 / 15,470 → 14,518); #1202 closed (record 238 — the #862 plane-row bound reaches the Attn node as one scalar); #1193 open (Qwen2 `cells` precreate so layer 0's `FusedQKV` hits the plane — Metal-trigger path, blocked by #678);
attention/KV: none open; cross-GPU #1170 closed in record 240 (accepted; kernel campaign redirected to #1209; #1069/#1071 closed in record 227, #1070 closed); #1209 open (Ampere raw-NB BT kernel campaign, filed from record 240);
tokenizer-adjacent #1093/#1094/#1104 are not GPU decode. Historical closed tickets: #871 (prefill
umbrella, closed), #977 (prefill rewrite, closed), #1022 (non-raw prefill, closed), #1031 (Q5_K W_dsc,
closed), #1036/#1038/#1039/#1040 (cross-GPU blockers, closed), #1100 (decode remap, closed),
#1099/#1103 (README refresh docs, closed), #200 (Qwen3 `FusedQkvNorm`, closed), #1105 (Qwen3 decode
umbrella, closed), #1111 (Q5_0 decode MMVQ, closed, record 214), #1107 (shape gates, closed,
record 209), #1108 (shape table, closed, record 215), #1109 (mixed-QKV epilogue, closed, record 216).
Landed: #1110 (Q5_K decode v1/v2 shape table; [record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md)), #1151 (Q4_K decode dense split-plane; [record 228](./cuda_optimization_steps/228-q4k-decode-dense-split-plane.md)), #1182 (decode `rms_norm_quant_pad40` one-pass fusion + hidden-dim block; [record 232](./cuda_optimization_steps/232-rms-norm-quant-pad40-one-pass.md)), #1185 (decode attention-output pad40 fusion into `gqa_attn_split_combine`; [record 233](./cuda_optimization_steps/233-attn-output-pad40-fusion.md)), #1189 (decode residual add fused into `rms_norm_quant_pad40`; [record 234](./cuda_optimization_steps/234-decode-residual-add-rms-fusion.md)), #1190 (keep the decode `MmqCache` plane across `Op::FusedQKV`; [record 235](./cuda_optimization_steps/235-fusedqkv-mmq-preserve.md)), #1194 (the unfused-FFN decode SwiGLU producer writes the pad40 q8 plane; [record 236](./cuda_optimization_steps/236-unfused-swiglu-quant.md)), #1200 (host nkv regime: only the live hd-128 f16 decode split-attention sibling launches; [record 237](./cuda_optimization_steps/237-attn-split-live-sibling.md)), #1201 (host nkv regime on the packed q8_0-KV decode split attention; [record 239](./cuda_optimization_steps/239-packed-hybrid-regime.md)), #1202 (the #862 plane-row bound reaches the Attn node as one scalar; [record 238](./cuda_optimization_steps/238-plane-rows-hint-key.md)).

**Decode evidence trail** (records; not every record touches decode):

- Foundations: [04](./cuda_optimization_steps/04-decode-start-stall-8o.md) 8o,
  [06](./cuda_optimization_steps/06-decode-mmvq-8e.md) 8e/8e②,
  [09](./cuda_optimization_steps/09-r2-mmvq-weight-streaming.md) R2,
  [10](./cuda_optimization_steps/10-r4-split-attention-dim-parallel.md) R4.
- D1–D4-4 campaign: [65](./cuda_optimization_steps/65-d1-decode-attribution.md) D1,
  [66](./cuda_optimization_steps/66-d2-kv-register-staging.md) D2,
  [67](./cuda_optimization_steps/67-d3-14b-attribution-bitwise-mmvq.md) D3,
  [68](./cuda_optimization_steps/68-d3a-fattn-rewrite-rpw.md) D3a,
  [69](./cuda_optimization_steps/69-d3-4-hybrid-rpw-dispatch.md) D3-4,
  [70](./cuda_optimization_steps/70-d3-5-fused-producer-a-quantize.md) D3-5,
  [71](./cuda_optimization_steps/71-d3-6-gqa-batching-reverted.md) D3-6,
  [72](./cuda_optimization_steps/72-d3-7-attnv-mmvq-rms.md) D3-7,
  [73](./cuda_optimization_steps/73-d3-8-fusedqkv-port.md) D3-8,
  [74](./cuda_optimization_steps/74-d4-2-b0-correctness-fix.md) D4-2,
  [75](./cuda_optimization_steps/75-d4-3-attention-attempt2-artifact.md) D4-3,
  [76](./cuda_optimization_steps/76-d4-4-dpl-q6k-final.md) D4-4.
- Speculative decode (closed): [83](./cuda_optimization_steps/83-d5-r-stage1-spec-loop.md) D5-R.
- Quant decode + packed KV: [103](./cuda_optimization_steps/103-q40-q80-mmvq.md),
  [104](./cuda_optimization_steps/104-q80-p32-split-plane.md),
  [107](./cuda_optimization_steps/107-c4-packed-q8-kv-cuda.md),
  [108](./cuda_optimization_steps/108-c4-dp4a-packed-q8-kv-cuda.md),
  [110](./cuda_optimization_steps/110-c4-pack-q8-decode-stall-attribution.md),
  [111](./cuda_optimization_steps/111-c4-packed-decode-epilogue-and-two-cell.md),
  [112](./cuda_optimization_steps/112-c4-packed-decode-four-cells-per-warp.md).
- Cross-GPU and memory: [187](./cuda_optimization_steps/187-memory-accounting-and-7b-default.md)
  (A2000/2080 Ti defaults + memory), [190](./cuda_optimization_steps/190-fused-rope-contraction-parity.md)
  (fused RoPE parity).
- Current ledger: [218](./cuda_optimization_steps/218-positions-cells-i32-memo.md) (#1142
  positions/cells memo + Qwen3 README rows); [217](./cuda_optimization_steps/217-qwen3-concat-fused-epilogue.md)
  (#1135 concat epilogue); [216](./cuda_optimization_steps/216-qwen3-mixed-qkv-epilogue.md)
  (#1108 + #1109 README window, other six rows);
  [215](./cuda_optimization_steps/215-small-id-mmvq-shape-table.md) #1108 shape table;
  [214](./cuda_optimization_steps/214-q5-0-decode-mmvq.md) #1111 Q5_0 decode MMVQ;
  [209](./cuda_optimization_steps/209-decode-mmvq-shape-gates.md) #1107 gates + README window;
  previous: [202](./cuda_optimization_steps/202-decode-remap-memgetinfo.md) #1100,
  [203](./cuda_optimization_steps/203-readme-performance-refresh.md) six-row window,
  [204](./cuda_optimization_steps/204-qwen3-readme-performance.md) eight-row window,
  [205](./cuda_optimization_steps/205-decode-gate-probe.md) gate probe.
- #1110 in [record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md): the q5_K decode v1/v2 shape table; the formal GB10 window (fixture
  `scripts/bench_cells/1110-gb10.toml`, pre-registered `77819d4`, amended `aec8a8a`) and its nsys
  v1/v2 launch split for 7B Q5_K_M, Qwen3-0.6B Q5_K_M and the 14B Q5_K_M control; the nsys custom
  families were corrected after the window (`9b55314`/`94b00ab`).
- This page: issue [#1113](https://github.com/yusiwen/minfer/issues/1113); prefill counterpart:
  [`CUDA-PREFILL-GEMM-CAMPAIGN.md`](./CUDA-PREFILL-GEMM-CAMPAIGN.md); historical ledger:
  [`CUDA_OPTIMIZATION.md`](./CUDA_OPTIMIZATION.md); index:
  [`cuda_optimization_steps/index.md`](./cuda_optimization_steps/index.md).

## 7. How these numbers were taken

- **README decode ledger (record 218 Qwen3 rows + record 216 other six rows; records
  217/215/214/209/204 previous)**: GB10 `dgxspark` (aarch64, sm_121, CUDA 13.0, driver 580.196.07),
  default env, f16 KV, `n_ctx=4096`, one minfer binary per window (`7ba63973…` for the record-218
  Qwen3 rows, `1bd1216c…` for record 216's six rows, `a66d02e4…` for record 217, `43401a8e…` for
  record 214, `977384ef…` for record 209, `610b0bbc…` for record 204), llama.cpp `llama-bench` at
  `ca3d5a3e1` (`ba18aeb9…` / `17a3e3ee…`), `pp2048` and `tg128`, 3 reps × 5 strict alternating rounds,
  medians; the record-234 window adds binary `6a826fce…` (base `ca5298b4…`) for the seven decode rows
  and a `pp512` prefill control; the README window is report-only, the formal bar verdicts are in record 218 §5, record
  217 §4.2, record 216 §4.2, record 214 §4.2 and record 209 §4. Commands, hashes and ranges: record
  218 §5/§6, record 217 §4.2/§4.4, record 216 §5 (plus its clean-memory rerun cells), record 215,
  record 214 §5, record 209 §1–§4 and record 204 §1–§2. The table's memory column is resident weights + optional planes
  (`memory_report.weights_bytes`), not peak VRAM (GB10 `nvidia-smi` peak is N/A).
- **Gate probe (record 205)**: scratch worktree off `31766d2`, four gate edits in
  `src/cuda/methods/dispatch.rs`, release CUDA; `minfer bench -p 0 -n 128 --n-ctx 4096 -r 3` per model;
  baseline = record 204; controls 7B Q4_K_M and 14B Q4_K_M; one 3-rep run, no alternating-round
  pairing, no correctness/tolerance/argmax/greedy gates. The probe worktree was temporary and removed;
  only the numbers in record 205 are durable.
- **#1110 q5_K shape-table window ([record 219](./cuda_optimization_steps/219-q5k-decode-shape-table.md))**: pre-registered in
  `scripts/bench_cells/1110-gb10.toml` (commit `77819d4`; the 14B generalization control was added
  by amendment `aec8a8a`): GB10 `dgxspark`, default env, f16 KV, `n_ctx=4096`, 3 reps × 5 strict
  alternating rounds, medians; primary 7B Q5_K_M `tg128` candidate/baseline ≥ 1.05 and
  candidate/llama ≥ 1.00; secondary Qwen3-0.6B Q5_K_M `tg128` ≥ 1.05; controls ≥ 0.99 (7B/14B/0.5B
  Q4_K_M, Qwen3 Q6_K and Q8_0, 7B Q5_K_M `pp2048`, 14B Q5_K_M); node-trace nsys census of the v1/v2
  launch split; greedy identity on the unaffected models. **Measured: 10/10 bars; 7B Q5_K_M 40.2 →
  43.8 tok/s = 1.0896× baseline / 1.0242× llama (crosses parity); Qwen3 Q5_K_M 297.0 → 337.5 =
  1.1362× baseline; 14B Q5_K_M 20.3 → 21.0 = 1.0345×; prefill 0.9947×; controls 0.9998–1.0006×;
  identity identical; nsys split as pre-registered (totals unchanged).**
- **Effective GB/s** is `raw offload bytes × tok/s` (GiB/MiB converted with 1.048576e6 bytes per MiB),
  the same denominator for both engines. It is not a DRAM counter: it includes embedding matrices that
  are not streamed (except Qwen3's tied embedding, which is), and ignores KV/activation traffic. Use it
  for ranking and the roofline sanity check; use nsys/`ncu` for per-kernel bytes when a lever depends on
  the exact traffic.
- **nsys** shares in §1/§4 come from `nsys profile -t cuda` on the probe binary for Qwen3-0.6B Q4_K_M and
  Q8_0 (`/tmp/nsys-q3-q4km.nsys-rep`, `/tmp/nsys-q3-q80.nsys-rep` on the probe box), kernel-time sum
  over the profile; the profile includes warmup and is used for composition, not absolute per-step
  time.
- **Tolerance**: any f32→MMVQ switch is the D3a tolerance class, not a byte claim; any kernel/layout
  change that preserves arithmetic is expected to pass the bitwise/dump/greedy identity gates. Every
  landing must state which class it is in.

## 8. What this page is not

This page is a **snapshot** of the decode model and the open fronts after the #1107 gates, the #1111 Q5_0
decode path, the #1108 shape table, the #1109 Qwen3 mixed-quant QKV epilogue, the #1135 concat epilogue,
the #1142 positions/cells memo and #1110's q5_K v1/v2 shape table (records 209, 214, 215, 216, 217, 218 and
219, 2026-12-28); the 2026-12-22 probe numbers remain frozen
to record 205. It does not
replace the records, and it does not claim that the proposed bars in §5 are measurements. When a
front lands, update §1 (current ledger) and §4/§5 (probe reading and open fronts), and add its record;
keep the historical probe numbers frozen to record 205. When a new probe falsifies a principle in §2,
add the falsified row in §3 and say which model died. That is how the prefill counterpart stayed
useful after eight figures and three falsified levers.

<- [Index of the step records](./cuda_optimization_steps/index.md) · [Prefill campaign](./CUDA-PREFILL-GEMM-CAMPAIGN.md) ·
[CUDA optimization ledger](./CUDA_OPTIMIZATION.md) · [Backend design](./CUDA-BACKEND-DESIGN.md)
