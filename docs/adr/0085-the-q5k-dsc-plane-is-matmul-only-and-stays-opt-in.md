# 0085. The Q5_K dsc plane is admitted only for a MatMul consumer, and stays opt-in

- Status: Accepted
- Date: 2026-12-19
- Issues: #1031, #1022

## Context

#1022 phase 1 (record [184](../cuda_optimization_steps/184-q5k-raw-decode.md)) brought Q5_K to
parity with a default-on raw-decode arm, and added an opt-in `W_dsc` plane for the same kernel
(`MINFER_MMQ_Q5K_DSC`, the q4_K r59 f32-pair mechanism). The default path adds no resident weight
plane; the opt-in path was measured at +91 MiB on 0.6B Q5_K_M and +1.42 GiB on 7B Q5_K_M.

The #1031 evaluation found two things the opt-in record did not state:

- **The 7B plane included a tensor no MatMul reads.** 7B Q5_K_M's 169 Q5_K tensors sum to
  **1,523,515,392 B = 1,452.94 MiB** under the `(id/32) * od * 8` formula. Its `token_embd.weight`
  is Q5_K and accounts for **136,249,344 B = 129.94 MiB**, while `output.weight` is a separate
  Q6_K tensor: the embedding plane is never looked up by the raw-NB kernel. The 168 `blk.*`
  MatMul tensors are **1,387,266,048 B = 1,323.00 MiB (1.292 GiB)**. 0.6B Q5_K_M has 168 Q5_K
  block tensors and a Q6_K `token_embd`, so its plane is already **95,420,416 B = 91.00 MiB**
  with no embedding plane. A tied-embedding model (no `output.weight`) makes `token_embd.weight`
  the lm_head MatMul input, so its plane *is* consumed.
- **Registration ignored the device.** The Q5_K plane was gated only by config flags, shape and
  payload. A Turing card (2080 Ti, sm_75) resolves `mmq_available = false`, so its raw-NB kernel
  cannot run, but it would still have built (and uploaded) a 1.29 GiB plane nothing reads.

The memory trade is also constrained by #1038's per-load optional-plane cap
(`free_at_load_start - raw_device_bytes - free/4`, record
[187](../cuda_optimization_steps/187-memory-accounting-and-7b-default.md)). On the 12 GB A2000,
7B Q5_K_M has 5,417 MiB of raw device weights and a **3,431 MiB** cap; its default Q6_K planes
already use about 3,005 MiB. With `MINFER_MMQ_Q5K_DSC=1`, the load skipped `q5k_dsc`
`blk.22.ffn_down.weight` (16 MiB) and then `q6k_exp`/`q6k_dpl`/`q6k_dsc` on `blk.23` (1/53/16 MiB),
raised peak VRAM from 9,663 to 10,201 MiB, and read 7B `pp512` **1,275.4 vs 1,285.5 tok/s
(−0.8 %)** — the displaced Q6_K planes cost more than the Q5_K plane gained. On GB10 the gains
are real and uncontended: 5-round `pp2048` default → opt-in is **1.0131× → 1.0820×** (0.6B,
+6.8 % over default) and **1.0035× → 1.0307×** (7B, +2.7 %).

## Decision

1. **Admission is consumer-aware.** A Q5_K `W_dsc` plane is built only for a Q5_K weight a MatMul
   consumes. `token_embd.weight` is embedding-only when the file has a separate `output.weight`
   and is refused for the plane; with tied embeddings it is also the lm_head MatMul input and is
   admitted. `output.weight` and block weights are MatMul consumers. Both loaders pass the
   consumer role into the shared registration rule (`src/models/weight_reg.rs`).
2. **The type, payload and shape gates are exact, and add the MMQ device gate.** The predicate
   requires `TensorType::Q5_K` (Q5_0 has the same 176 B / 256 values ratio and must be refused by
   type), payload exactly `od * (id / 256) * 176`, `id % 256 == 0`, `od % 2 == 0`, the config
   gates and `cuda.mmq_active()`. Turing/sm_75 therefore builds no plane. q4_K and q6_K plane
   admissions are intentionally unchanged.
3. **The decision is pure and CPU-tested.** `q5k_dsc_plane_admitted` and `q5k_matmul_consumer` in
   `src/models/weight_reg.rs` decide; `register_cuda_weight` carries it out. A CPU test covers the
   MatMul admit, non-MatMul refusal, tied/untied mapping, the Q5_0 same-length type gate, exact
   payload, shapes and gates; direct-call tests of the Q5_K kernel are unchanged.
4. **The default stays opt-in (`MINFER_MMQ_Q5K_DSC`, default off).** The default prefill path
   remains memory-neutral. The measured 0.6B/7B gain does not justify making every 7B user pay
   1.29 GiB and displacing existing Q6_K planes on a 12 GB card; promoting it would need a
   fit-gated or per-model policy, which is a separate decision and a new ADR.
5. **A smaller representation is not adopted without bit-identity.** An f16 storage pair is
   refused: `d*sc` / `-dmin*m` are not f16-exact. A sample of the cached cells found 18,337 of
   20,096 pairs mismatching on 0.6B and 17,207 of 20,160 on 7B (a single counterexample is enough:
   0.6B `blk.0.attn_k` row 0's first pair is f32 `0.004952967166900635` vs f16 round-trip
   `0.00495147705078125`). The f32 pair is kept.

## Alternatives considered

- **Promote default-on globally (Option A of #1031).** Rejected on the measured trade: +6.8 %/+2.7 %
  on 0.6B/7B for +91.00 MiB/+1.292 GiB, with the 12 GB A2000 cap already saturated by the
  existing Q6_K defaults; on that box the opt-in run is *slower* (0.8387× vs 0.8453× llama) and
  skips Q6_K planes. A fit-gated default could avoid the cap interaction but is a new mechanism and
  a separate decision, not a reason to flip the default now.
- **Skip every `token_embd.weight` by name.** Rejected: tied-embedding models use the same tensor
  as the lm_head MatMul, so a name-only rule would silently drop a consumed plane. Passing the
  consumer role keeps both cases correct.
- **A per-model default (small models on, 7B off).** Not adopted: it introduces a size heuristic
  where the per-load budget already adapts per device, and would complicate the config contract for
  one cell's +6.8 %. It can be revisited with measurements if the default policy is reopened.
- **Leave registration device-agnostic.** Rejected: Turing would pay 1.29 GiB for a plane its raw
  kernel cannot dispatch; the MMQ gate costs one boolean in the pure predicate.
- **Store the pair as f16.** Rejected by the bit-identity evidence above; adopting a non-identical
  plane would change numerics for a memory saving the default is not taking anyway.

## Consequences

- The 7B opt-in plane drops from **1,452.94 MiB to 1,323.00 MiB** (129.94 MiB of embedding plane
  no longer built); 0.6B stays **91.00 MiB**; tied-embedding Q5_K models keep their lm_head plane.
- The default path, its memory footprint, its Q8_0/Q4_K/Q6_K/legacy neighbours and the A2000
  7B default (9,663 MiB peak, 0.8453× llama, no optional-plane skips) are unchanged; Q5_K's
  opt-in benefit remains available on headroom devices (GB10: 1.0820× / 1.0307×).
- Turing no longer builds a Q5_K plane it cannot read; the q4_K/q6_K registration behaviour is
  deliberately left as it is.
- The memory-gain trade is now recorded in one place (record 184 §5 and #1031) instead of being
  re-litigated from the 1.42 GiB figure; a future default promotion starts from the 1.292 GiB
  post-skip number and must answer the A2000 cap interaction.
- The pure predicate is covered by the CPU test suite; the test-count ledger moves by one
  platform-neutral test. No file format, public API, default gate or kernel arithmetic changes.

## References

- The measurement and decision record: [record 184](../cuda_optimization_steps/184-q5k-raw-decode.md)
  §5; the A2000 cap context: [record 187](../cuda_optimization_steps/187-memory-accounting-and-7b-default.md);
  the cross-GPU row: [record 186](../cuda_optimization_steps/186-cross-gpu-matrix.md) §4.1.
- The registration rule this extends: [`src/models/weight_reg.rs`](../../src/models/weight_reg.rs);
  the plane builder: [`src/cuda/methods/weights.rs`](../../src/cuda/methods/weights.rs); the
  loaders that pass the consumer role: `src/models/qwen2/loader.rs`, `src/models/qwen3/loader.rs`.
- The related decisions: [ADR-0035](./0035-the-q4k-dsc-plane-admission-is-two-gates.md) (q4_K
  admission gates) and [ADR-0038](./0038-the-per-tensor-registration-dispatch-is-one-shared-rule.md)
  (one shared registration rule).
- Issues [#1031](https://github.com/yusiwen/minfer/issues/1031),
  [#1022](https://github.com/yusiwen/minfer/issues/1022),
  [#1024](https://github.com/yusiwen/minfer/issues/1024),
  [#1038](https://github.com/yusiwen/minfer/issues/1038).
