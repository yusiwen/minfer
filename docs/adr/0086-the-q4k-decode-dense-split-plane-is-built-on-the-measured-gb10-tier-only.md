# 0086. The Q4_K decode dense split-plane is built on the measured GB10 tier only

- Status: Accepted
- Date: 2026-12-29
- Issues: #1151

## Context

D3b (#1151, [record 228](../cuda_optimization_steps/228-q4k-decode-dense-split-plane.md)) adds
a Q4_K decode **dense split-plane (dpl)**: a per-row `[qs: nbe*128 B][sc: nbe*16 B]` sibling at
a 32-byte row stride, so a 64-element pair's 32 qs bytes become one aligned 32-byte load
(`LDG.E.ENL2.256` on sm_121) and its 16-byte header one `uint4`. The per-pair math and the
accumulation/reduction order are the raw v2 / r8 kernels' verbatim, so decode output is
**bitwise-identical**. Measured on GB10: the 112-launch microbenchmark moved 1,090.9 → 988.5
µs/token (217.2 GB/s true), and the formal primary (Qwen3-0.6B Q4_K_M `tg128`) reads 1.0395×
baseline / 1.0675× llama with zero plane skips. The sibling plane costs +214.7 MB on 0.6B,
+3.12 GB on 7B, +6.41 GB on 14B and +29.6 MB on 0.5B after the shadowed-plane skip below.

Two interactions make this a decision rather than a merge:

- **The optional-plane budget is sequential.** On the 12 GB A2000, 7B Q4_K_M's per-load cap
  (4.19 GB) is already all but saturated by the prefill / q6_K planes (baseline: 249 admitted,
  7 skipped). The first implementation registered `q4k_dpl` per tensor in order under
  `plane_budget_ok`, so the candidate admitted **69** `q4k_dpl` planes and skipped **71**,
  displacing **80 `q4k_dsc` + 42 q6_K planes** into skips (candidate 200 skipped vs baseline 7).
  Decode still read 0.9952× (smoke bar passed, identity identical), but A2000's Q4_K floor 2048
  leaves only o/down as decode MMVQ consumers (42 of the 112 launches), the admitted planes
  included 70 `id = 1024` shapes that card never runs through MMVQ, and the displaced prefill
  planes would regress its prefill.
- **The 32-byte load's gain is an sm_121 measurement.** No other tier has measured the plane;
  the dense layout's wide load compiles to a single `LDG.E.ENL2.256` only on the measured row.

## Decision

1. **Build the plane only on the measured tier.** `device_tier::q4k_dpl_available(tier)` is
   true only for the measured GB10 row (`Nvidia`, cap key 1210) — the same pattern as
   `decode_q4k_min_id`'s #1107 row. `CudaState` resolves it once at init; on every other tier
   `register_weight_q4k_dpl` returns **before** the budget query, so those tiers build nothing
   and record no skip, keeping their existing plane set, `decode_q4k_min_id` floor and raw path.
   `MINFER_Q4K_DPL=0` remains the GB10 opt-out.
2. **Admission stays exact and consumer-aware.** The plane is built only for Q4_K MatMul weights
   with `id % 256 == 0`, exact payload `od * (id / 256) * 144` (ADR-0035's equality rule), under
   `plane_budget_ok("q4k_dpl", ...)`, and never for an embedding-only `token_embd.weight`
   (ADR-0085 / #1116). The plane is keyed by the raw weight's device pointer and freed with it
   (ADR-0078).
3. **A tensor shadowed by a fused concat builds no plane.** `blk.{i}.attn_qkv` and
   `blk.{i}.ffn_gu` own the `nt == 1` decode matmul; `q4k_dpl_shadowed_names` mirrors the
   loaders' concat creation (`fuse_qkv` / `fuse_ffn`, layer on device, matching type + input
   dim, FFN `gate.ne[1] <= 16384`) and skips the separate Q4_K tensors' planes, while
   `register_cuda_concat_weight` gives the concat its own plane. This removes 98 planes / 132 MB
   on 0.6B, 42 / 130 MB on 7B and 168 / 4.32 GB on 14B of planes no decode matmul reads.
4. **The dense kernels stay bitwise.** No tolerance class: 112/112 launches memcmp-equal in the
   microbenchmark, a six-shape dense-vs-raw unit gate, and two real-model greedy identities
   identical. Any future dense layout change keeps that claim or does not land.
5. **A future tier extends the predicate, not the default.** Enabling the plane on another tier
   (e.g. Blackwell consumer sm_120) requires a measurement on that tier first; until then that
   tier keeps its plane set, Q4_K floor and raw path.

## Alternatives considered

- **Budget-order admission on every tier (the first implementation).** Rejected by the A2000
  7B smoke: 69 partial admissions displaced 80 `q4k_dsc` + 42 q6_K planes into skips (200
  skipped vs 7) for an unproven gain, with only o/down as consumers there.
- **Give `q4k_dpl` a separate sub-cap or register it last.** Rejected as a weaker mechanism: on
  A2000 a 3.1 GB unmeasured family would still take budget from the measured ones; the tier
  gate is one boolean and matches the `decode_q4k_min_id` precedent.
- **Default off everywhere (`MINFER_Q4K_DPL` opt-in).** Rejected on the measured GB10 result:
  1.0395× primary with 7/7 bars and ample GB10 headroom (cap 57.9 GB; admitted planes 0.36 /
  0.76 / 7.80 / 14.84 GB on 0.5B/0.6B/7B/14B), and the shadowed-plane skip already removed the
  unused half of the plane.
- **Keep planes for the concat-shadowed tensors.** Rejected: they are read by no decode matmul;
  skipping them cuts 14B's plane from 10.72 GB to 6.41 GB.
- **A tolerance-class layout change.** Rejected: same values and same order (record 76's
  principle) keeps the claim bitwise and the identity trivially identical.

## Consequences

- GB10's four Q4_K_M decode rows gain 1.0047–1.0395× (primary 1.0395× / 1.0675× llama) and
  `Weights+planes` become **0.93 / 1.20 / 11.81 / 26.34 GiB** (0.5B/0.6B/7B/14B); setting
  `MINFER_Q4K_DPL=0` restores the exact previous footprint.
- A2000/Turing keep their plane set, Q4_K floor 2048 and raw path; the tier gate is pinned in
  `device_tier::tests` and `plane_report_tests` (a gated tier records no skip tally).
- The optional-plane class table grows from eight to nine (`MEMORY-POLICY-DESIGN.md` §1.1) and
  the MMQ gate family from eight to nine flags; both carry the same row/flag shape as their
  predecessors and link this decision.
- `q4k_dpl_shadowed_names` and `register_cuda_concat_weight` must stay in step if the concat
  registration ever changes: a shadowed tensor building a plane is the waste this decision
  removes, and a concat losing its plane would drop the decode consumers to the raw path.
- The `od = 1024` group's 200.4 GB/s (ceiling ~211 true at 56 launches) stays tracked on #1151
  as a launch-geometry / fixed-cost residual, not a layout one.

## References

- The measurement and decision record: [record 228](../cuda_optimization_steps/228-q4k-decode-dense-split-plane.md);
  the q6_K dpl precedent: [record 76](../cuda_optimization_steps/76-d4-4-dpl-q6k-final.md); the
  qs-only prefill plane NULL: [record 100](../cuda_optimization_steps/100-qs-plane-drift.md).
- The related decisions: [ADR-0035](./0035-the-q4k-dsc-plane-admission-is-two-gates.md) (q4_K
  payload equality), [ADR-0038](./0038-the-per-tensor-registration-dispatch-is-one-shared-rule.md)
  (one shared registration rule), [ADR-0085](./0085-the-q5k-dsc-plane-is-matmul-only-and-stays-opt-in.md)
  (consumer-aware plane admission), [ADR-0078](./0078-a-cuda-weight-is-released-with-its-model-and-a-capture-holds-a-lease.md)
  (companion-plane ownership).
- Files: `src/device_tier.rs`, `src/models/weight_reg.rs`, `src/cuda/methods/weights.rs`,
  `src/cuda/methods/mmvq.rs`, `src/cuda/kernels/mmvq_skipwrite.cu`.
- Issue [#1151](https://github.com/yusiwen/minfer/issues/1151); follow-up #1143 (record 220).
