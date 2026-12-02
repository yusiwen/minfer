# CUDA Optimization Step Documents — Master Index

This directory is the expansion layer of [`docs/CUDA_OPTIMIZATION.md`](../CUDA_OPTIMIZATION.md):
it writes **every step** of the twelve sessions, the two Phase-8 batch records
(78–79), and ~60 optimization levers from
2026-08-29 → 2026-09-09 as a standalone, readable document — background, the GPU
principle (arguing with arithmetic), real code before/after, verification methods,
results, and lessons.

**Reading guidance**: only care about the current state → read
[`docs/CUDA_OPTIMIZATION.md`](../CUDA_OPTIMIZATION.md) §1 (current status) and the
[doc 77 methodology](77-verification-methodology.md) at the end of this directory;
want to understand why a mechanism is the way it is → find that step in the table
below; want to follow the whole campaign → read in number order — the story is
continuous.

**Status legend**: 🟢 LANDED · 🔵 MEAS-ONLY · 🔴 REVERTED (with the veto mechanism) · ⚪ CLOSED (no code, or analytical conclusions)

The writing contract is in [STYLE.md](https://github.com/yusiwen/minfer/blob/master/docs/cuda_optimization_steps/STYLE.md).

---

## Part I · Foundations (Era A: Phase 7/8, 2026-08-29 → 08-30)

| # | doc | topic | status |
|---|---|---|---|
| 01 | [phase7-cuda-backend](01-phase7-cuda-backend.md) | CUDA backend: raw-FFI device layer + graph backend (the 30.7 tok/s starting point) | 🟢 |
| 02 | [wmma-f16-prefill-gemm-8m](02-wmma-f16-prefill-gemm-8m.md) | wmma f16 tiled GEMM: 30.7→1204 tok/s (39×) | 🟢 |
| 03 | [fa-tiled-prefill-attention-8n](03-fa-tiled-prefill-attention-8n.md) | FA-style tiled prefill attention: 176→8.5 ms/layer (20×) | 🟢 |
| 04 | [decode-start-stall-8o](04-decode-start-stall-8o.md) | decode start stall: killing the 635 ms heavyweight clone (724→35 ms first step) | 🟢 |
| 05 | [persistent-f16-cache-8p](05-persistent-f16-cache-8p.md) | resident f16 weight cache + dequant folded into the GEMM (→~1400 tok/s) | 🟢 |
| 06 | [decode-mmvq-8e](06-decode-mmvq-8e.md) | decode MMVQ (dp4a × q8_0): +37% on q4_K | 🟢 |
| 78 | [phase8-correctness-batch](78-phase8-correctness-batch.md) | the 8a review batch (11 fixes) + the F32-matmul latent bug + 8h①/8i tests | 🟢 |
| 79 | [phase8-coverage-batch](79-phase8-coverage-batch.md) | KV f16, shaped Q8_0 GEMM, split-K attention, Q5_K/Q5_1/Q5_0 kernels, the 8l llama baseline | 🟢/🔵 |

## Part II · The R-and-P5 sessions (Era B: R/P5, 2026-08-31 → 09-01)

| # | doc | topic | status |
|---|---|---|---|
| 07 | [r3-small-model-overhead](07-r3-small-model-overhead.md) | small-model per-token overhead: prefill single-split | 🟢 |
| 08 | [r1-int8-mmq-prefill-gemm](08-r1-int8-mmq-prefill-gemm.md) | int8 MMQ prefill GEMM (opt-in): the parity-first strategy | 🟢 |
| 09 | [r2-mmvq-weight-streaming](09-r2-mmvq-weight-streaming.md) | MMVQ weight-streaming rework: tg128 +6.9% | 🟢 |
| 10 | [r4-split-attention-dim-parallel](10-r4-split-attention-dim-parallel.md) | split-attention dim-parallel rewrite: the bulk of the @2K gap | 🟢 |
| 11 | [p5-gemm-tiles-fa-rewrite](11-p5-gemm-tiles-fa-rewrite.md) | P5: TM=128 big tiles + FA rewrite (2.37×→1.43×) | 🟢 |

## Part III · The q4_K campaign (Era C: r5–r37, 2026-08-31 → 09-05)

| # | doc | topic | status |
|---|---|---|---|
| 12 | [r5-r6-rerank-rewrite-spec](12-r5-r6-rerank-rewrite-spec.md) | re-ranking + the structural rewrite spec | ⚪ |
| 13 | [r7-r8-raw-byte-kernel](13-r7-r8-raw-byte-kernel.md) | raw-byte kernel + wide tile + FA probe | 🟢 |
| 14 | [r9-llama-mmq-reference](14-r9-llama-mmq-reference.md) | llama.cpp MMQ reference decode; the shape axis closed | ⚪ |
| 15 | [r10-r11-inner-loop-port](15-r10-r11-inner-loop-port.md) | reference inner-loop decomposition port; ILP verification | 🟢 |
| 16 | [r12-warp-tile-ldmatrix](16-r12-warp-tile-ldmatrix.md) | 16-chain warp tile + ldmatrix | 🟢 |
| 17 | [staging-shape-family](17-staging-shape-family.md) | the x-tile / j-tile / cp.async-db staging shape family | ⚪ |
| 18 | [r13-counter-forensics](18-r13-counter-forensics.md) | counter forensics vs llama.cpp | ⚪ |
| 19 | [r14-b-fragments-ldmatrix](19-r14-b-fragments-ldmatrix.md) | ldmatrix B fragments + widened scale reads | 🟢 |
| 20 | [r15-f32-acc-mma-rank1](20-r15-f32-acc-mma-rank1.md) | f32-accumulate mma probe + rank-1 term2 rescale | 🟢 |
| 21 | [r16-narrow-kernel-rank1-fold](21-r16-narrow-kernel-rank1-fold.md) | the narrow kernel gains the rank-1 fold | 🟢 |
| 22 | [r17-wide-warp-remap](22-r17-wide-warp-remap.md) | wide warp remap 32od×64tok | 🔴 |
| 23 | [r18-load-time-b-preexpansion](23-r18-load-time-b-preexpansion.md) | load-time B pre-expansion (W_exp's debut) | 🔴 |
| 24 | [r19-weight-l2-residency](24-r19-weight-l2-residency.md) | weight L2 residency | 🔴 |
| 25 | [r20-split-phase-a-staging](25-r20-split-phase-a-staging.md) | split-phase A staging | 🟢 |
| 26 | [r21-coalesced-block-linear-a](26-r21-coalesced-block-linear-a.md) | block-linear coalesced A staging | 🔴 |
| 27 | [r22-qa8-xor-swizzle](27-r22-qa8-xor-swizzle.md) | qa8 XOR swizzle (the d/ssum fold reverted separately) | 🟢 |
| 28 | [r23-f16-wall-decomposition](28-r23-f16-wall-decomposition.md) | f16-path wall decomposition + FA_TKV lift | 🔴 |
| 29 | [r24-scheduling-ladder](29-r24-scheduling-ladder.md) | the scheduling-structure ladder (the +1.5% bar calibrated) | 🔴 |
| 30 | [r25-sass-opcode-census](30-r25-sass-opcode-census.md) | the SASS opcode census; the unroll wall's inertia | ⚪ |
| 31 | [r28-nb-kernel-2blocks](31-r28-nb-kernel-2blocks.md) | the Direction-A raw-nibble NB kernel, 2 blocks/SM | 🟢 |
| 32 | [r29-nb-kd-loop-unroll](32-r29-nb-kd-loop-unroll.md) | the NB kd-loop unroll | 🟢 |
| 33 | [r30-swar-unpack](33-r30-swar-unpack.md) | SWAR unpack: the compiler already did it | ⚪ |
| 34 | [r31-qmajor-sda-repack](34-r31-qmajor-sda-repack.md) | the q-major sda scale-read rearrangement | 🟢 |
| 35 | [r32-finite-lever-sweep](35-r32-finite-lever-sweep.md) | the finite-lever sweep: both regions bounded | ⚪ |
| 36 | [r33-hybrid-inner-loop](36-r33-hybrid-inner-loop.md) | the hybrid inner-loop port: falsified by SASS identity | 🔴 |
| 37 | [r34-quantize-transpose-prepass](37-r34-quantize-transpose-prepass.md) | the quantize-transpose prepass (+9.72% of layout-transform locality) | 🟢 |
| 38 | [r35-scale-predecode](38-r35-scale-predecode.md) | scale pre-decode | 🔴 |
| 39 | [r36-a-frag-wavefront](39-r36-a-frag-wavefront.md) | A-fragment wavefront economics: H1 falsified | ⚪ |
| 40 | [r37-post-parity-attribution](40-r37-post-parity-attribution.md) | post-parity whole-prefill attribution | ⚪ |

## Part IV · q6_K-FA and the promotion (Era D: r38–r60, 2026-09-05 → 09-06)

| # | doc | topic | status |
|---|---|---|---|
| 41 | [r38-q6k-bt-rawbyte-mma](41-r38-q6k-bt-rawbyte-mma.md) | the q6_K BT-style raw-byte mma kernel (+2.9%) | 🟢 |
| 42 | [r39-q6k-kdr2-double-buffer](42-r39-q6k-kdr2-double-buffer.md) | q6_K KDR=2 double buffer (+13.3%) | 🟢 |
| 43 | [r40-third-resident-block](43-r40-third-resident-block.md) | the `launch_bounds(256,3)` third resident block (+13.0%) | 🟢 |
| 44 | [r41-q6k-bexpand-uint4](44-r41-q6k-bexpand-uint4.md) | q6_K B-expand uint4 widen (+30.7%) | 🟢 |
| 45 | [r42-stage-wide-dsc-read](45-r42-stage-wide-dsc-read.md) | stage-wide dsc scale reads | 🔴 |
| 46 | [r43-pc-sampling-attribution](46-r43-pc-sampling-attribution.md) | PC-sampling attribution; the pre-expand-B parity FAIL | ⚪ |
| 47 | [r44-wexp-stride-mismatch](47-r44-wexp-stride-mismatch.md) | the W_exp stride-mismatch root cause; the fix wall-neutral | 🔴 |
| 48 | [r45-cpasync-q6k-a-staging](48-r45-cpasync-q6k-a-staging.md) | cp.async q6_K A-side staging | 🔴 |
| 49 | [r46-fap1-fa-audit](49-r46-fap1-fa-audit.md) | FAP1: the FA audit + occupancy/conflict levers (−11% kernel but wall-neutral) | 🔴 |
| 50 | [r47-converged-wall-decomposition](50-r47-converged-wall-decomposition.md) | the converged-regime wall decomposition | ⚪ |
| 51 | [r48-fap2-register-softmax](51-r48-fap2-register-softmax.md) | FAP2: register-resident softmax (FA 2.43×, prefill +5.6%) | 🟢 |
| 52 | [r49-a-quantize-shared-dedup](52-r49-a-quantize-shared-dedup.md) | the A-quantize prepass's shared-A dedup | 🟢 |
| 53 | [r50-fa-tkv-16](53-r50-fa-tkv-16.md) | FA_TKV 32→16 | 🔴 |
| 54 | [r51-producer-fused-a-quantize](54-r51-producer-fused-a-quantize.md) | producer-fused A quantize (mode 1) | 🟢 |
| 55 | [r52-skip-write-mode2](55-r52-skip-write-mode2.md) | skip-write mode 2 (`MINFER_MMQ_A_FUSE=2`) | 🟢 |
| 56 | [r53-q6k-wexp-cpasync-bundle](56-r53-q6k-wexp-cpasync-bundle.md) | the q6_K bundle: W_exp + cp.async B staging (prefill 1.05×) | 🟢 |
| 57 | [r54-q6k-exp-optout](57-r54-q6k-exp-optout.md) | the `MINFER_MMQ_Q6K_EXP` opt-out (−5.04% for 1.52 GB back) | 🟢 |
| 58 | [r55-swiglu-roofline-prefill-graph](58-r55-swiglu-roofline-prefill-graph.md) | the swiglu roofline + prefill CUDA-Graph (both recorded on the books and skipped) | ⚪ |
| 59 | [r56-q6k-a-cpasync-wdsc](59-r56-q6k-a-cpasync-wdsc.md) | the q6_K A-side bundle: A cp.async + the W_dsc plane | 🟢 |
| 60 | [r57-fa-kv-staging-db](60-r57-fa-kv-staging-db.md) | FA KV staging double buffer | 🔴 |
| 61 | [r58-q4k-bt-cpasync-transplant](61-r58-q4k-bt-cpasync-transplant.md) | the q4_K BT spec + cp.async-db2 transplant (−12.6%, the pipeline value formula) | 🔴 |
| 62 | [r59-q4k-wdsc-plane](62-r59-q4k-wdsc-plane.md) | the q4_K W_dsc plane + riders | 🟢 |
| 63 | [r59b-clean-remeasure](63-r59b-clean-remeasure.md) | the clean re-measurement + the baseline-pollution correction | ⚪ |
| 64 | [r60-promotion-default-on](64-r60-promotion-default-on.md) | the promotion: the verified gate set flipped default-on (the 1.080× path) | 🟢 |

## Part V · The decode campaign (§2D: D1–D4-4, 2026-09-07 → 09-09)

| # | doc | topic | status |
|---|---|---|---|
| 65 | [d1-decode-attribution](65-d1-decode-attribution.md) | D1 attribution: the split-attention staging depth is the only kernel that grows with KV | ⚪ |
| 66 | [d2-kv-register-staging](66-d2-kv-register-staging.md) | D2: explicit K+V register staging (+2.0% @1641) + two negative results | 🟢 |
| 67 | [d3-14b-attribution-bitwise-mmvq](67-d3-14b-attribution-bitwise-mmvq.md) | D3-1 14B attribution + the D3b bitwise MMVQ trio (1a/1b/1c) | 🟢/🔴 |
| 68 | [d3a-fattn-rewrite-rpw](68-d3a-fattn-rewrite-rpw.md) | D3a: the 4-warp fattn rewrite reverted (rpw pathology) + the tolerance gate package calibrated | 🔴 |
| 69 | [d3-4-hybrid-rpw-dispatch](69-d3-4-hybrid-rpw-dispatch.md) | D3-4: the hybrid rpw dual-kernel dispatch landed; the L2 prefetch reverted | 🟢 |
| 70 | [d3-5-fused-producer-a-quantize](70-d3-5-fused-producer-a-quantize.md) | D3-5: fused-producer decode A quantize (quantize launches −78%) | 🟢 |
| 71 | [d3-6-gqa-batching-reverted](71-d3-6-gqa-batching-reverted.md) | D3-6: GQA batching — all gates green, still reverted; the 5× L2 re-read was not the residual | 🔴 |
| 72 | [d3-7-attnv-mmvq-rms](72-d3-7-attnv-mmvq-rms.md) | D3-7: attn_v MMVQ routing + the rms wide-block/positions memo | 🟢 |
| 73 | [d3-8-fusedqkv-port](73-d3-8-fusedqkv-port.md) | D3-8: FusedQKV ported to CUDA (both layer classes covered, short KV breaks through) | 🟢 |
| 74 | [d4-2-b0-correctness-fix](74-d4-2-b0-correctness-fix.md) | D4-2: the B0 latent correctness fix (7B dropped 13.5% of down-proj) + all bitwise axes closed | 🟢 |
| 75 | [d4-3-attention-attempt2-artifact](75-d4-3-attention-attempt2-artifact.md) | D4-3: attention attempt 2 NO-GO + the llama-bench artifact correction | 🔴 |
| 76 | [d4-4-dpl-q6k-final](76-d4-4-dpl-q6k-final.md) | D4-4: dpl dense split-plane q6_K (+5.5/+4.3%, +7.7/+8.1%); PDL/fused-FFN closed | 🟢 |
| 80 | [d5-0-cost-model](80-d5-0-cost-model.md) | D5-0: the speculative-decoding gate — measured costs + acceptance p≈0.68–0.70; conditional go at d=2, gate = nt=3 verify amortization ≥ 2.5× | 📏 |
| 81 | [d5-1a-verify-gate-measured](81-d5-1a-verify-gate-measured.md) | D5-1a: the gate measured end-to-end (`specverify` instrument) — C_T(3)=106 ms, per-token amortization 0.52× vs ≥2.5× required; nt=2–8 batched path costs a flat ~35 ms/token (no regime anywhere), real tile step only at M≥16 → **D5 CLOSED** by the pre-registered stop rule; external check: llama-cli `-md` (same pair) lands at 0.99–1.00× | 🔴 |
| 82 | [small-m-multi-token-mmvq](82-small-m-multi-token-mmvq.md) | small-M dispatch fix: multi-token MMVQ + token-looped legacy kernels — 7B nt=3 105.9→29.4 ms (3.60×), nt=8 5.75×, marginal 34.4→4.3 ms/token; bitwise batched-vs-serial on all 8 quants; pre-registered 2.5× bar missed at 1.87× (cost-model error recorded); D5 verdict unchanged | 🟢 |

## Part V-B · D5-R — speculative decoding reopened and closed (2026-09-12)

The doc 81 §4.3 errata voided the original closure's external anchor, doc 82
made the verify amortization real (2.14× at nt=3), and the plan was rewritten
([`SPECULATIVE-DECODING-PLAN.md`](../SPECULATIVE-DECODING-PLAN.md)) with the
old plan kept as an appendix. Six records:

| # | doc | what | verdict |
|---|---|---|---|
| 83 | [d5-r-stage1-spec-loop](83-d5-r-stage1-spec-loop.md) | the greedy d=2 loop (`--spec-draft`): second GraphCache, lazy accept loop (unit-tested), namespaced weight registries + `nb_bt_only` global-mix fix — the three single-model assumptions a second model breaks; 14B d=2 = 1.34×/1.58× | 🟢 |
| 84 | [d5-r-stage2-dual-engine-battery](84-d5-r-stage2-dual-engine-battery.md) | same-window dual-engine protocol (3 reps × prose/code × 4 cells): minfer 1.33×/1.59× vs llama 1.64×/2.08× — the whole gap = verify row marginal (8.8 vs 2.5 ms/row) | 🟢 |
| 85 | [d5-r-stage3-verify-marginal-ledger](85-d5-r-stage3-verify-marginal-ledger.md) | nsys per-kernel ledger: nt=3 marginal 17.6 ms = attention nt 2–63 hole 9.0 (legacy per-(token,head) kernel vs the 0.8 ms split path) + matmul 8.1 + elt 1.9 + idle 0.7; nt=9 = dispatch cliff onto padded GEMM | 📏 |
| 86 | [d5-r-stage4a-attention-verify-shapes](86-d5-r-stage4a-attention-verify-shapes.md) | one gate: fa_prefill nt≥64 → nt≥2 — C_T(3) 56.9→48.8, C_T(9) 101.3→86.4; e2e 1.42×/1.68× (code ≥ llama's same-window 1.64×); ledger projection validated ~5% | 🟢 |
| 87 | [d5-r-stage4b-multi-mmvq-nt16-closed](87-d5-r-stage4b-multi-mmvq-nt16-closed.md) | multi-MMVQ nt 9–16: groups-of-8 = parity (weights re-streamed per group), acc[16] = register spill (111 ms) → doc-82 GEMM boundary stands; d=8 retired (0.71× prose projected, 0.63× measured in doc 88) | 🔴 |
| 88 | [d5-r-stage5-final-battery](88-d5-r-stage5-final-battery.md) | final battery: minfer d=2 **1.42×/1.68×** (35.7/42.5 tok/s) = 95%/88% of llama's absolute speed; capture prize verified already banked (R3-B); D5-R closes | 🟢 |
| 89 | [d5-r-row-marginal-localization](89-d5-r-row-marginal-localization.md) | the absolute-gap leader localized without ncu: cold-L2 real-kernel bench + chain nsys + ablation — q4_K 2.4 / q6_K 1.0 / norm-quant 0.7 ms/row; ~half the matmul term = block-per-row activation re-read; fix menu priced (R-rows-per-block, small-M mma, chain hygiene) | 📏 |
| 90 | [d5-r-rrows-per-block-closed](90-d5-r-rrows-per-block-closed.md) | menu item 1 implemented → measured → reverted: ~0 at d=2 (chain keeps act rows L2-hot; block-parallel latency hiding dominates utilization); nt≥6 flatten recorded; small-M mma re-confirmed as the only lever of size | 🔴 |
| 91 | [mma-path-block-starvation](91-mma-path-block-starvation.md) | BT GEMM already mma.m16n8k32; small-M floor root-caused to block starvation (ntb=1 → 40 blocks); conditional double-buffer shipped (bitwise-safe, prefill guarded); K-split designed as the fix that revives d=8 | 🔬 |
| 92 | [ksplit-shipped-flip-resolved-no](92-ksplit-shipped-flip-resolved-no.md) | K-split (grid.z + deterministic reduce) shipped for both BT kernels behind the gate; C_T(9) 86.4→72.9 but the ≤55 flip condition failed — multi-MMVQ stays production; residual = per-tile staging serialization; nt 9..64 auto-ksplit → §3b: enabled on the default path by user decision (default C_T(9) 73.0; d=8 still acceptance-bound) | ✅ |
| 93 | [draft-quant-and-greedy-identity](93-draft-quant-and-greedy-identity.md) | draft-quant swap is a mixed knob (±3 pts acceptance, opposite signs per cell); greedy identity test FAILS — spec ≠ sequential, flips traced to batched verify attention/softmax; nt-invariance campaign proposed with the identity test as acceptance criterion | 🔬 |
| 94 | [greedy-identity-and-d8-crossing](94-greedy-identity-and-d8-crossing.md) | greedy identity achieved (spec = sequential byte-for-byte; attention nt-invariance + penalty-window cap); d=8 crosses on code with q4_k_m (46.6 tok/s, 96% of llama); prose stays d=2 | ✅ |
| 95 | [adaptive-draft-depth](95-adaptive-draft-depth.md) | adaptive per-round draft depth (beta acceptance + min-window costs + 10% hysteresis + optimism for unseen depths); identity boundary pinned — verify nt ≤ 8 bitwise (multi-MMVQ), nt=9 BT lm_head tolerance-class → adaptive capped at d=7; all four gates pass; adaptive BEATS the best static on both code cells (46.5/48.4 vs 43.9/46.6 tok/s) — the buggy static sweep had never measured d=3..7 | ✅ |
| 96 | [nt9-profile-phase0](96-nt9-profile-phase0.md) | nt=9 verify profiled (stop-gate measured): BT-MMQ = 84% of GPU time, attention ~1%; ncu: both BT kernels at ~20% of both roofs, **smem scoreboard stalls = 40–59% of warp cycles** → doc 92's staging serialization confirmed dominant; gate verdict PROCEED; cp.async double-buffer staged as the bitwise-preserving Phase-1 lever (narrow EV: prefill lever / identity-relaxed d=8, not spec throughput) — Phase 1 re-priced separately, below 战役 97 | ✅ P0 |
| 97 | [spec-conversation-server](97-spec-conversation-server.md) | speculative decoding in `--cnv` and `serve` (Engine trait hooks + SpecAwareEngine + sibling spec loops mirroring the plain decode token-for-token); server position/termination contract (seed carry, mid-batch stop/EOG ends the turn); **pre-existing plain-server bug fixed**: cross-request slot GraphCache reuse leaked stale KV (identical requests hid it) → per-request cache reset | ✅ |
| 98 | [bt-cpasync-null](98-bt-cpasync-null.md) | 96 Phase 1 measured: cp.async double-buffered staging brought to the q4_K BT kernel (full r56 treatment, dbuf extended to ksplit) → **NULL on GB10** (kernel µs / C_T / pp512 all baseline-within-noise; dbuf on/off identical) — the BT stall is compute-side (ldmatrix→mma chains), not staging; remaining levers are tolerance-class → patch reverted per doc-90 discipline, D5-R closed at its identity-safe ceiling | ⚫ |
| 99 | [fastverify-p0-p1](99-fastverify-p0-p1.md) | fast-verify P0/P1: doc 98's tolerance-class claim corrected (int mma exact → wider bitwise-safe set); fragment prefetch / non-volatile mma / cp.async all measured NULL; **B-plane XOR swizzle landed** (shared wavefront excess 40%→0, −4.3% kernel instance, bitwise 4/4); pc-sampling re-attributes the stall to **L1TEX latency × 16-warp occupancy ceiling** → knob not built, EV re-priced down | ✅ |
| 100 | [qs-plane-drift](100-qs-plane-drift.md) | the last priced lever (aligned qs plane) measured **timing-NULL under interleaved A/B**; sequential "−12.4%" was clock-ramp drift (±7–12% band, 208 MHz idle → 3 GHz) — sequential before/after runs on dgxspark are invalid instruments; repack family closed, D5-R fully closed | ⚫ |
| 101 | [steady-state-method](101-steady-state-method.md) | doc 100's rule made executable: time-budget warmups in specverify/bench; headline table re-measured tight (pp512 2083 ± 7.2; adaptive 35.9 prose / 44.8 code; d8 collapse reproduced) — doc-95 absolutes confirmed as drift artifacts, structure exact | ✅ |
| 102 | [draft-scale-sweep](102-draft-scale-sweep.md) | bigger drafts lose (acceptance bounded by the target, not draft capacity) — default draft stays 0.5B Q4_K_M; flushed + fixed a latent qwen3-loader namespaced-registration bug (Q6_K padded weights under raw name → both models to CPU); post-EOS token-text gate relaxed to warning, cross-family identity 4/4 | ✅ fix + null |
| 103 | [q40-q80-mmvq](103-q40-q80-mmvq.md) | q4_0/q8_0 decode joins the MMVQ family (8e structure, NEW CODE ONLY — every landed K-quant kernel/arm untouched, size-floored gates + `MINFER_NO_Q40_MMVQ`/`MINFER_NO_Q80_MMVQ` fallbacks): 7B q4_0 tg128 48.1→**56.8** (+18.1%), 7B q8_0 26.7→28.8 (+7.9%), 7B q8_0 spec e2e 26.8→**68.0 tok/s (+154%)**; same-file llama.cpp comparison — q4_0 decode **1.045× faster** than llama.cpp, q8_0 closed 0.87×→0.94×; pp512 unchanged ✓, suite 187/0/3, q8_0 identity 4/4 | ✅ |
| 104 | [q80-p32-split-plane](104-q80-p32-split-plane.md) | nsys located doc 103's remaining q8_0 gap inside the kernel (97% of decode GPU time; 16 scattered 2B weight loads per block at a 34B lane stride = ~2x q4_0's L1TEX wavefront cost per byte) → **p32 split planes** (payload 32B/block 16B-aligned for uint4 x2 + dense 2B d plane, traffic unchanged, raw registration untouched, byte-equal outputs): 7B Q8_0 tg128 28.5→**31.9-32.1** (+12.3% over f32) = **parity with llama.cpp** (0.87x→0.94x→1.00x), spec e2e 69.1→**79.0 tok/s** = 2.47x sequential; q4_0-p32 and 36B-pad variants measured and rejected | ✅ |
| 105 | [device-tier-tables](105-device-tier-tables.md) | T-series T1: cc-keyed device tier table + selector (`device_tier.rs`, pure data, offline-tested) — GB10 Measured, consumer rows Adopted from llama.cpp (Blackwell K-quant caps 5/6/7, Orin K-quants→1, Turing mmq=false ruling #4), GENERIC fallback; `MINFER_DEVICE_TIER` override; mmq gate = resolved tier flag; batch caps tabled but unwired (R8). Encoding fix: runtime cc is 1201, table keys llama-encoded via conversion | ✅ |
| 106 | [query-formula-gates](106-query-formula-gates.md) | T-series T2: auto-ksplit SM-count parameterization (target max(256,2*SM), GB10-invariant), BT smem feasibility gate (single-source C formula + `cuda_mmq_smem_bytes()`; **R2 fixed** — externs now query the selected device, not device 0), plane VRAM budget gate on all optional planes (p32/W_exp/W_dsc) for 8 GB unified-memory devices. Tile candidates + cap activation + T3 deferred per plan | ✅ |
| 107 | [c4-packed-q8-kv-cuda](107-c4-packed-q8-kv-cuda.md) | C4 #144: the packed Q8_0 cache's two missing tuned routes — the **packed fused decode epilogue** (`attn_bias_rope_store_q8_0`, one thread per (head, 32-element K block) and per V block, the store's own quantizer) and the **packed FA prefill** (`fa_prefill_kv<CAUSAL,MAP,LAYOUT>` dequantizes each block into the same f16 tile; general kernel stays the fallback). Qwen3-0.6B pp2048 564.5 → **8231.1 tok/s** (14.58x; packed/f16 14.7x → 1.038x); 0.5B tg128 q8_0 161.5 → **170.1** (1.052x, the pre-registered 1.15x bar missed — the ticket's 1.18x was the f16-weight arm's cut). Two new device gates, three mutations, 124 launch sites | 🟢 |
| 108 | [c4-dp4a-packed-q8-kv-cuda](108-c4-dp4a-packed-q8-kv-cuda.md) | #186: the **dp4a packed Q8_0 K dot** — the decode split-K body accumulates `int` (`__dp4a`) against a per-(head, block)-quantized query and scales by `d_q*d_k` once per block; K is never converted to float (V still is). Bar named first (load-attributable share ≥ 10%), measured **20.3%** on the 0.5B's hd-64 decode where both layouts share one 1-warp geometry; landed at 0.5B tg128 171.95 → **193.30** (1.124x, packed/f16 1.396x → 1.242x) and Qwen3-0.6B tg128 123.98 → **136.66** (parity with its f16 136.73); `pp2048` flat. Real-model class re-measured (tail 2.479504, argmax 0.5527, greedy 9/9); prefill/verify left alone by measurement | 🟢 |
| 109 | [c4-packed-q8-kv-l1-request](109-c4-packed-q8-kv-l1-request.md) | #202: the packed Q8_0 KV cell's **L1 request count**, no layout change — the four `s8` K/V quant loads per 4 elements become two `u16` loads (`34k + 2 + 4m` is always 2-byte aligned even when only odd blocks are 4-byte aligned). The counter moves exactly as the ticket's mechanism predicted — packed/f16 L1 load-sector ratio **1.712x → 0.9845x** (792 904 → 455 840), instructions −2.17% — but the **pre-registered +2% `tg128` bar was NOT cleared (+0.27%: 193.13 → 193.65, medians of 5 interleaved rounds)** and the kernel is only 1.4-1.7% faster (nsys). A **partial refutation**: the 1.23x packed/f16 decode residual is *not* L1-request-bound (not L2: 0.56x, not instructions: 1.10x, not sectors: 0.98x). Landed counter-only, byte-identical, no layout/session/CPU change; the latency hypothesis is filed for the next attribution | 🟢 counter-only |
| 110 | [c4-pack-q8-decode-stall-attribution](110-c4-pack-q8-decode-stall-attribution.md) | **#212: the packed Q8_0 decode residual's stall attribution** — packed is **2.13x** the f16 kernel's duration (nsys median 39 232 vs 18 400 ns) on **1.10x** its instructions; the named stall is **long-scoreboard, 10.09 vs 3.03** cycles/issued inst at the same geometry. Two load-side levers measured against a bar named first and both **null**: the byte control issues 1.66x the loads / 1.74x the sectors for the same bytes at the *same* long-scoreboard (2.4% slower), and a bit-identical deferred-conversion staging arm reads **+0.09%** on `tg128` (5 rounds; reverted — and the clean rebuild without the branch is a regression: kernel median 46 592 vs 39 584 ns, `tg128` −2.98%). Closing it needs a numerics- or format-changing reshape (aligned block layout, or more warps/splits), not a kernel tweak | 🟠 refuted lever | 
| 111 | [c4-packed-decode-epilogue-and-two-cell](111-c4-packed-decode-epilogue-and-two-cell.md) | **#633/#843: the packed Q8_0 decode residual 1.239x → 1.0139x** — the step decomposition found **half** the gap outside #212's scope: the packed QKV epilogue's K/V sections were 4 threads each running a 32-element serial loop (**21.6 → 1.92 µs/layer**, bitwise 123/123 + 65/65), and the hd-64 split kernel packed two KV cells per warp with 16-lane groups (**attention 38.53 → 20.58 µs/layer**). Step gap 0.998 → 0.058 ms; 8 decode-step logits byte-identical, 4/4 prompts × 24 tokens; option 1 (aligned block) rejected for this residual (record 104 + #202) and handed to Metal (#844); prefill remains @2k (#845) | 🟢 |
| 112 | [c4-packed-decode-four-cells-per-warp](112-c4-packed-decode-four-cells-per-warp.md) | **#847: the packed decode passes f16 — 1.0139x → 0.9705x** — four KV cells per warp at hd 64 (four 8-lane groups, 8 dims per lane, two `dp4a` per lane, 3-shuffle reduce, 2-level merge), so the warp's serial cell iterations halve again (8.5 → ~4.25) with the combine untouched; partial kernel **20.65 → 13.34 µs/layer**; 8k decode 1.044x → 0.906x; the 4-way merge is tolerance-class, not byte-identical (2.48 vs 2.50 from f32); the body is `MAP`-parameterized so the map and span encodings still agree bitwise | 🟢 |
| 113 | [c4-packed-decode-metal-fused-epilogue](113-c4-packed-decode-metal-fused-epilogue.md) | **#844: the packed decode takes the QKV fusion on Metal, and the rope becomes bit-equal** — the ticket's LSU premise is refuted: on the f16 arm `MINFER_NO_FUSE_QKV=1` costs 556 of the packed arm's 679 µs gap, so **82 % was the lost fusion** (the read path is ~1 %), and two kernel attempts (wide load: 1.2 %; simdgroup store: 11 %) bought nothing under the keep rule. The capability `writes_packed_kv_from_fused_epilogue` (ADR-0084) names the question; the packed store arm resolves K/V into the concat buffer and runs the unfused chain's own `kernel_store_kv_q8_0` (one node, three dispatches). A probe then split the remaining delta: concat matmul **0/1152**, fused bias+rope **103/1152 at 2⁻²⁴** — FMA contraction — so `common.h` holds one `rope_rotate` with an explicit `fma` and fused vs unfused is **bit-equal for f32/f16/q8_0** (0 of 121/91 dumps), at the cost of ≤ 1 ulp on every Metal rope output. Class 2 followed the same way (same kernel once per section, 7 nodes → 1, +0.31 % on the 7B). Gaps: hd 64 `-p 8` **634 → 124.8 µs (1.210× → 1.041×)**, `-p 2048` **730 → 233.8 (1.212× → 1.068×)**, hd 128 `-p 8` **698 → 282.7 (1.164× → 1.066×)**, `-p 2048` 445 → **10.5 (1.078× → 1.002×)** | 🟢 |
| 114 | [c4-packed-q8-kv-hd128-column](114-c4-packed-q8-kv-hd128-column.md) | **#848/#842: the hd-128 column measured, and the four ratios the book quotes, on one tree** — hd 64 decode **0.9712x** (record 112 reproduced to 0.07 %) / prefill **1.2451x**; hd 128 decode **1.0043x** / prefill **1.0796x**, the column's first current-tree figures (the pair they replace came from a 2026-09-27 tree and the #144 round). Decode at hd 128 is parity within 0.5 %, and the kernel trace accounts for it per layer: the packed one-warp body **42.18 µs** vs f16's 4-warp hybrid **39.65 + 0.80** (dud) and the packed epilogue **+0.29** = **+55.4 µs of a 6.30 ms step** against −30.3 µs of cross-arm matmul noise — the geometry #848 would fix is worth ≤0.9 % of a step. Prefill is a separate defect: both arms take FA at hd 128 and packing's tile staging makes `fa_prefill_kv` **+44.8 %** per launch (18.8 of the 18.6 ms delta) | 🟢 | 
| 115 | [c4-packed-q8-kv-hd64-prefill](115-c4-packed-q8-kv-hd64-prefill.md) | **#845: the hd-64 prefill takes the FA body** — the gate was the head dimension, and `fa_prefill_kv` only had the output-fragment count spelled for hd 128 (`acc[8]`, five `ob < 8` loops); templating it and admitting hd 64 turns a 1.22x ratio into **2 668 → 11 534 tok/s (4.32x)** f16 and **2 189 → 11 418 (5.22x)** packed, with the packed/f16 factor at **1.0102x** (was 1.2191x) and 1.0380x at 8k (was 1.4223x). The attention kernel goes 72.7%/78.5% of the prompt to 2.0%/2.5%; the prompt is now matmul-bound. Numerics: FA tile 3.44e-4/6.72e-4 against the CPU reference (the legacy body is 3.5e-5 and 10x *tighter*), model-level greedy 9/9 packed-vs-f32 | 🟢 |
| 116 | [c4-packed-q8-kv-once-per-layer](116-c4-packed-q8-kv-once-per-layer.md) | **#858: the packed prefill stages once per layer** — the per-tile repeat dequantized every K/V row `ceil(nt/64)` = 32 times per layer; `dequant_kv_q8_0_f16` writes the layer's window into an f16 plane once (35.68 µs, memory-bound) and the FA kernel runs its unchanged f16 body over it (410.94 µs against the per-tile 552.74). hd-128 `pp2048` packed/f16 **1.0349x → 1.0206x** (bar <=1.03x); hd 64 also 1.2% better (0.9982x f16); **bit-identical** to the per-tile route by construction and by gate; plane 16 MiB transient at `n_ctx` 4096, named | 🟢 |
| 117 | [c4-packed-q8-kv-window-plane](117-c4-packed-q8-kv-window-plane.md) | **#862: the staging plane is window-bounded, and a budget guard can refuse it** — record 116's pass is memory-bound (35.68 µs/layer at hd 128) and its *memory* was sized from the arena because the window "was device data"; it is host data one step earlier, in `fill_input_i32`, so `max(position)+1` (bucketed to 256 rows) now sizes the plane: **8 MiB instead of 16 MiB** at `n_ctx` 4 096 and **8 MiB instead of 128 MiB** at 32 768. Time unchanged (hd-128 `pp2048` 1.0144x the per-tile arm, hd 64 0.9989x), output bit-identical, and a guard refuses above 1/8 of free device memory with the per-tile route as the documented fallback — driven on the device by both a sizing gate and an armed-refusal gate | 🟢 |
| 118 | [c4-fa-prefill-double-buffer](118-c4-fa-prefill-double-buffer.md) | **#865: double-buffered FA staging — where it fits** — the k-loop issued `cp.async`, committed, `wait_group 0` and synced, so every tile paid the copy before the maths; prefetch-ahead with two tile pairs halves that where the shared-memory budget allows: hd-64 f16 launch **172.9/170.2 → 165.5/165.6 µs (−4.3%)**, and the packed staged arm inherits it. At hd 128 the same variant costs a resident block (52,224 B vs 34,816 against a 102,400 B/SM budget) and measured **+14.6%** — recorded and **not shipped**; the kernel there is byte-identical to before. Prompt-level effect at hd 64 ~0.1%, inside noise | 🟢 |
| 119 | [c4-fa-tile-128](119-c4-fa-tile-128.md) | **#865: a 128-row FA tile** — 8 warps per block instead of 2 blocks of 4, which halves the blocks, the `__syncthreads()` count and the staged K/V bytes per query row: hd-128 f16 launch **416.3 → 383.4 µs (−7.9%)**, packed staged **413.8 → 382.5 µs (−7.6%)**, hd 64 flat; `pp8192` f16 **7 463.7 → 7 696.8 tok/s (+3.1%)** where attention's share is visible. **Bit-identical**: 119/119 graph-dump files (prefill/decode logits, layer-0 K/V) match the previous binary. The tail store becomes a predicated per-element write (the f32 staging would be 64 KB at the wider tile) and hd 128 needs the smem opt-in again (52,224 / 69,632 B) | 🟢 |
| 120 | [c4-fa-profile-counters](120-c4-fa-profile-counters.md) | **#865: the FA launch under counters** — `ncu` (as root, launched through the system loader) reached the kernel: 2.02 active warps/scheduler, 72.5% no-eligible cycles, stalls 26% L1TEX scoreboard + 11% `__syncthreads`, tensor pipe 38.7% active. Acting on those two: **three tile buffers + prefetch-after-compute** (one barrier per tile instead of two) → hd-128 launch **382.9 → 372.6 µs (−2.7% nsys, −8.9% ncu locked-clock)**, barrier stall 0.78→0.64, scoreboard 1.90→1.66; hd 64 keeps its record-119 scheme (flat). Bit-identical (119/119 dumps). Also records the ncu permission/loader recipe that finally made counters collectable | 🟢 |
| 121 | [c4-fa-shape-study](121-c4-fa-shape-study.md) | **#865: the tile-shape study — occupancy is reachable and still loses** — five shapes at hd 128, `pp2048`: the shipped one (128 rows, three tile buffers, stride `hd+8`) is **372.6 µs**; the best 2-resident-block shape (112 rows, single buffer, **13.1 warps/SM** vs 8) is **429.0 µs (15% slower)** because a one-buffer pipeline's barrier stall rises 0.64→1.95 and its scoreboard 1.66→4.13; unpadded stride is **1 077.9 µs** (87% shared-load wavefronts are conflict replays). Nothing is proposed; corrects record 120's 2-block shared-memory threshold. The pipeline is monotone (1/2/3 buffers = 444.5/382.9/372.6 µs) and at its 102,400 B ceiling | 🟢 |
| 122 | [c4-vs-llama-same-cell](122-c4-vs-llama-same-cell.md) | **The same cell against llama.cpp** — first measurement at *our* shape (`pp2048`, 0.6B Q8_0, hd 128, `-ub 2048`) with llama's own `ca3d5a3e1` build: llama-bench **19 571.6 tok/s** (f16 KV) / **15 337.7** (q8_0) vs minfer **8 123.4 / 7 817.4** → **2.41× / 1.96×** end-to-end. Kernel level the other way: `fa_prefill_kv` **499.9 µs** vs llama's `flash_attn_ext_f16` **537.6 µs** (and 533.0 incl. the staging pass vs 601.8 on q8_0 KV) → **attention at parity or ahead**; the wall gap is the Q8_0 prefill GEMM **921.1 vs 162.0 µs** per launch (5.7×, 193 launches/pass), while quantize/swiglu/norms are at parity. 0.5B q4_0: 2.48× / 2.35× | 🟢 |
| 123 | [q80-gemm-decomposition](123-q80-gemm-decomposition.md) | **#871 step 1: the Q8_0 GEMM per shape** — seven launches of layer 0, same order both engines, `ncu` locked clocks: our **240.6-271.9 µs/GMAC** against llama's **45.6-65.0**, i.e. **4.07×-5.44× uniformly** (no shape stands apart). Worst ratio **`ffn_down` 5.44×** (`od 1024, K 3072`); biggest absolute slice the FFN trio (**4.70 ms of 8.00 ms/layer**). SOL: ours **memory 64-73% / compute 18-21%** (L1TEX staging saturates, tensor pipe idles) vs llama 25/25 → the per-MAC staging stream (r13's diagnosis), not DRAM or the grid. Bar set on `ffn_down`: 1 600 → ≤ 730 µs; closing the family would take the prefill to ~25 000 tok/s from 8 123 | 🟢 |
| 124 | [q80-gemm-staging-depth](124-q80-gemm-staging-depth.md) | **#871 step 2: two negative results and the constraint behind them** — `MMQ_KD` 8 → 16 **cannot launch** (dynamic smem 94,208 → **188,416 B** vs the 101,376 B per-block opt-in cap; `KD = 9` already needs 105,984 B, so 8 is the ceiling). The fallback (one 4-byte load instead of two 2-byte loads + shift/or in the q8_0 B staging) was **rejected by the parity gate**: a 34-byte block makes `blk + 2` 4-byte aligned only when `j·nb32 + c` is odd, and the misaligned rows read zeros (`max diff 29.696 at 2072, got 0`). Reverted, tree unchanged, all three GEMM gates green. **The 34-byte layout is the constraint** — widening and `cp.async` both need a repacked (padded) q8_0 layout, the q6_K `q6_stride` template; candidates ranked in the record | 🟢 |
| 125 | [q80-gemm-p32-plane](125-q80-gemm-p32-plane.md) | **#871 step 3: the aligned p32 payload plane, implemented and rejected** — the prefill B-staging reads the already-registered p32 planes (32 B payload, 16-byte aligned + 2 B scale plane) so two 2-byte loads + shift/or become one aligned 8-byte load. **Bit-identical** (new parity arm compares both paths bit-for-bit) and **slower**: `attn_o` **+15.1%**, `ffn_down` +0.6% (scale plane), `+13.1% / +11.3%` with the raw scale. Diagnosis: the raw 34-byte block reads in ~128 sectors and the split plane reads in ~128 too — **the staging is sector-bound, not instruction-bound** (unlike q6_K's 210-byte blocks), and a 48-byte padded block would add 41% weight bytes. Reverted; the surviving levers are larger panels, stream-K, or a persistent weight panel | 🟢 |
| 126 | [q80-gemm-chunk-major](126-q80-gemm-chunk-major.md) | **#871 step 4: the chunk-major weight plane (LANDED, opt-in)** — blocks laid out per 32-k chunk so a chunk's 64 rows are contiguous: **global-load sectors −10.9%** on every class (the ideal is llama's 7.3 M; ours was 22.0 M, now 19.6 M) and `pp2048` **8 758.6 → 9 139.9 tok/s (1.0435×)** over three alternating rounds, and **8 797.2 → 9 264.1 (1.0531×)** on a quiet box after the co-tenant stopped (GEMM family −3.0%). Bit-identical (parity arm + 65/65 dump files). `MINFER_MMQ_Q80_KMAJOR=1`, default off because the plane doubles the q8_0 weight bytes. Next: the same layout for the **A** scratch, which is the remaining 128 sectors/chunk | 🟢 |
| 127 | [q80-gemm-a-chunk-major](127-q80-gemm-a-chunk-major.md) | **#871 step 5: the chunk-major A scratch (LANDED, opt-in)** — the pad40 activation plane written per 32-k chunk, so the GEMM's A staging reads one coalesced run: **8 694.4 → 9 398.9 tok/s (1.0810×)** in its own configuration and **8 448.8 → 9 317.8 (1.1028×)** against the shipped default — the fused-A producer it replaces was net negative for q8_0. Bit-identical (65/65 dumps + the same-binary control). Gated on `MINFER_MMQ_Q80_KMAJOR=1` **and** `MINFER_MMQ_A_FUSE=0` because a layout mismatch in the quantize cache re-derives a dead f32 source (a silent nondeterminism the control caught, 51/65 files). Two traps recorded: the ABI `stream`-last rule and the cache/layout one | 🟢 |
| 128 | [q80-gemm-fuse-policy](128-q80-gemm-fuse-policy.md) | **#878 step 4: the fused-A producer is consumer-gated, and the chunk-major planes become the default** — `RmsNorm`/`SwiGLU` fuse only when every consumer reads the transposed `_t` plane (K-quant), computed once per graph in the allocator and carried onto the backend; a q8_0 GEMM keeps the f32 write and the native quantize, so the A-cm layout needs no fuse gate. One knob, default **on**: `pp2048` **8 990.4 → 9 541.6 tok/s (1.0613×)**, 65/65 dumps identical; +100% q8_0 weight bytes behind `plane_budget_ok` | 🟢 |
| 129 | [mmq-kd4-occupancy](129-mmq-kd4-occupancy.md) | **#882 phase 1: `MMQ_KD=4` — two resident blocks beat one** — dynamic smem 94 208 → 47 104 B, so 2 blocks/SM hide staging latency; the pre-registered note flips on a quiet device: `pp2048` **9 541.6 → 10 352.0 tok/s (1.0850×)**, 65/65 dumps bit-identical, suite 869/0/62 | 🟢 |
| 130 | [mmq-kd-runtime-selection](130-mmq-kd-runtime-selection.md) | **#884 step 2: the staging depth is chosen by the device** — `mmq_nt_kernel` templated on `KD`, depths 4 and 8 instantiated, `pick_kd` decides once per device from the shared-memory cap, `MINFER_MMQ_KD` overrides, the init log names the choice. Both arms through **one binary**: `pp2048` **10 282.9 (kd=4) vs 9 564.9 (kd=8) = 1.0751×**, 65/65 dumps bit-identical, parity green at both depths, suite 872/0/62 | 🟢 |
| 131 | [mmq-kd2-four-blocks](131-mmq-kd2-four-blocks.md) | **#882: the occupancy curve — four resident blocks win, `KD=2` is the default** — instantiated depth 2; the rule becomes "maximise resident blocks (up to four), then the largest depth", so GB10 picks **2 with 4 blocks/SM** (23 552 B of 101 376). `ffn_down` profile at depth 4: memory-latency bound (76.9% memory, 27.5% compute, 49.4% of issue cycles stalled on the L1TEX scoreboard). `pp2048` **10 590.8 tok/s**, 1.0219× depth 4, 1.11× depth 8; bit-identical; parity at 2/4/8; suite 872/0/62. Also states why the naive two-stage `cp.async` form does not fit and what shape does | 🟢 |
| 128 | [q80-gemm-fuse-policy](128-q80-gemm-fuse-policy.md) | **#878 step 4: the fused-A producer is consumer-gated, and the chunk-major planes become the default** — `RmsNorm`/`SwiGLU` fuse only when every consumer reads the transposed `_t` plane (K-quant), computed once per graph in the allocator and carried onto the backend; a q8_0 GEMM keeps the f32 write and the native quantize, so the A-cm layout needs no fuse gate. One knob, default **on**: `pp2048` **8 990.4 → 9 541.6 tok/s (1.0613×)**, 65/65 dumps bit-identical. Costs +100% of the q8_0 weight bytes, behind `plane_budget_ok` | 🟢 |

## Part VI · Methodology

| # | doc | topic |
|---|---|---|
| 77 | [verification-methodology](77-verification-methodology.md) | the verification system in full: the gate chain, the GB10 tool protocol, the master library of transferable rules |

---

## State at the campaign's close (2026-09-12, after D5-R)

| | tg128 | @long KV | device memory |
|---|---:|---:|---:|
| Qwen2.5-7B Q4_K_M | **1.074×** vs llama.cpp | **1.052×** @1.6K | ~10.4 GB |
| Qwen2.5-14B Q4_K_M | **1.018×** | 0.950× @3.3K | ~14.1 GB |

Prefill: 7B pp3314 ~3581 tok/s (**1.080×**); 14B pp3254 ~1830 tok/s (**1.12×**).
Speculative decoding (D5-R, closed): 14B+0.5B q4_0 d=2 = **1.42×/1.68×**
(prose/code, 35.7/42.5 tok/s) = 95%/88% of llama.cpp's absolute speculative
speed in the same window; d=8 measured 0.63× (retired). Open leads: ncu on
the small-M MMQ gap (counter permissions), nt-invariant accumulation
(prose acceptance + exact greedy identity).
