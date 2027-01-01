# 194 · #1068 0.5B non-256 tail — legacy raw-NB + Q8_0 panel tail on GB10 (A2000 cross-check)

> **Result**: the 0.5B hidden-896 tail is now on the fast paths. On GB10, 5 strict alternating
> `pp2048` rounds (f16 KV): **Q4_0 15,498.3 → 28,745.8 tok/s (1.855× over `4ffc4bd`; 0.9834×
> llama)**, **Q4_K_M 14,945.7 → 26,930.7 (1.802×; 0.9571× llama)**, **Q5_K_M 9,434.9 → 31,672.9
> (3.357×; 1.1439× llama)**. All three clear the pre-registered `current/llama >= 0.95` bars
> (`bar_misses = 0`); the target ≥1.0× is met on Q5_K_M, with Q4_0/Q4_K_M at 0.983×/0.957×. The
> generic controls are unchanged, so the gain is the tail paths. **A2000 cross-check**: 0.8792× /
> 0.8753× / 0.9269× vs llama (15,099.9 / 14,190.1 / 14,640.2), a large gain over record 186's
> 0.4701× / 0.3022× (Q4_0 / Q5_K_M) but below the same 0.95 bar; follow-up
> [#1074](https://github.com/yusiwen/minfer/issues/1074); the follow-up landed in record
> [195](./195-05b-tail-p3-fusion-staging.md): GB10 Q4_0/Q4_K_M/Q5_K_M now read **1.0588× /
> 1.0538× / 1.1542×** (31,068 / 29,662 / 31,949 tok/s), and A2000 reaches 0.9279× / 0.9320× /
> 0.9319× (0.95 bar still missed by 1.8–2.2 %, accepted with residual attribution). **Correctness**: tail shapes
> `(70,896,33)`, `(128,896,70)`, `(70,288,33)`, `(128,640,70)` are now in `cuda_prefill_mmq_parity`
> (legacy raw == generic bitwise; Q8_0 panel == generic bitwise; liveness counters asserted); both
> 0.5B greedy identities match generic; GB10 full suite **687 / 0 / 22** (all targets **901 / 0 / 63**);
> A2000 parity passed; 0.6B/7B regression **0.9938–1.0085×** (all ≥0.99 bars pass). The Q5_K
> half-block tail is not needed: the cached 0.5B files' 896-wide weights are legacy q5_1/q5_0 or
> q8_0, while Q5_K/Q4_K/Q6_K appear only on `ffn_down` K=4864 and were already raw. **Date**:
> 2026-12-19. **Boxes**: `dgxspark` (GB10, CUDA 13.0, driver 580.196.07) and `nuc11btmi7` (A2000,
> CUDA 12.8.93, driver 595.112.07). **Baseline**: `4ffc4bd` (pre-#1068 master). **Candidate**: this
> PR's branch (GB10 binary `3c9fdd4d…`, A2000 `029e719e…`). **Fixtures**:
> `scripts/bench_cells/1068-05b-tail-gb10.toml`, `1068-regression-gb10.toml`.

## 1. What the 0.5B files actually contain

Parsing the cached GGUFs (Qwen2.5-0.5B-Instruct, hidden 896, ffn 4864):

| 0.5B file | `ffn_down` (K=4864) | 896-wide block weights | token_embd / output |
|---|---|---|---|
| Q4_0 | 168 q4_0 (already raw) | 6 per layer q4_0 (incl. attn_v) | q4_0 / q8_0 |
| Q4_K_M | 12 Q4_K + 12 Q6_K (already raw) | 5 per layer q5_0; attn_v 12 q5_0 + 12 q8_0 | q5_0 / q8_0 |
| Q5_K_M | 12 Q5_K + 12 Q6_K (already raw) | 5 per layer q5_1; attn_v 12 q5_1 + 12 q8_0 | q5_1 / q8_0 |

So `#1068` is **not** a Q5_K half-block issue: the 896-wide weights are legacy q5_1/q5_0 (plus q8_0
attn_v), and Q5_K/Q4_K/Q6_K are already raw at K=4864. The work is (P1) the legacy raw-NB tail
and (P2) the Q8_0 panel tail. The earlier "0.5B Q5_K_M remains generic" wording in records
183–185 referred to the pre-#1068 gate; the tensor mix above is recorded in the #1068 P0
comment.

P0 baseline: `4ffc4bd`, binary `bd2274b7…`, 5 rounds, `minfer_n = 0`, f16 key-value (KV) cache,
llama `ca3d5a3e1`.

| cell | llama med (range) | current med (range) | ratio | generic (`MMQ_RAW=0`) med | current/generic |
|---|---:|---:|---:|---:|---:|
| Q4_0 | 29,293.4 (29,063.0–29,453.0) | 15,498.3 (15,369.4–15,578.5) | 0.5291× | 11,970.3 | 1.295× |
| Q4_K_M | 28,015.0 (27,928.2–28,253.5) | 14,945.7 (14,911.4–15,062.0) | 0.5335× | 9,653.8 | 1.548× |
| Q5_K_M | 27,762.3 (27,671.0–27,841.8) | 9,434.9 (9,341.8–9,483.3) | 0.3398× | 6,995.9 | 1.349× |

All three pre-registered 0.95 bars failed at P0 — the expected starting point.

## 2. Implementation

**P1 — legacy raw-NB tail** (`src/cuda/kernels/mmq_nb.cu`, `mmvq_aquant.cu`, `src/cuda/methods.rs`,
`prefill_mmq.rs`):

- `quantize_q8_0_pad40_t` / `mmq_quantize_transposed` pad the transposed A plane to whole 8-chunk
  KDR tiles (`nchunk_pad = ceil(nchunk/8)*8`), zero-filling tail chunks; whole-256 shapes have
  `nchunk_pad == nchunk`, so their A layout is unchanged.
- `mmq_raw_nb_bt_kernel` reads A with `nchunk_pad`. Its legacy staging keeps the uint4 fast path
  for full rows and, for a tail shape, chooses the widest natural width `walign` (16/8/4/2 B)
  that divides the row stride, copying only the valid blocks of the last k-tile. A legacy row
  stride such as `28*18 = 504 B` is not 16-B aligned; a naive uint4 load faults with
  `cudaErrorMisalignedAddress`, which the first parity run caught, and `walign` is the fix. The
  compute loop already breaks at `c >= nchunk`.
- Legacy dispatch accepts `id % 32 == 0`; Q5_K/Q4_K/Q6_K keep whole-256 gates. No new resident
  weight plane is added; tail groups stay out of the fused/mode-2 window (standalone prepass),
  which preserves the dead-write safety.
- Prewarm sizes use the padded `max_nchunk_pad`.

**P2 — Q8_0 panel tail** (`src/cuda/methods/prefill_mmq.rs`, `src/cuda/kernels/mmq_raw.cu`):

- The q8_0 panel dispatch accepts `id % 32 == 0` (`q80_pad48` registration already allowed
  `id % 32`; `mmq_quantize_a_swz` / `quantize_q8_0_a_swz` already zero-pad the tail).
- `mmq_raw_wide_nt_kernel`'s sds staging now guards `j < od && c < nchunk`; without it, a tail
  tile read past the padded plane.
- New liveness site `cuda_mmq_q80_panel` asserted by the parity gate.

## 3. GB10 results

Final run (binary `3c9fdd4d…`, `ca3d5a3e1` expected and seen, all 45 rounds, `command_failures=0`,
`provenance_failures=0`, `bar_misses=0`):

| cell | arm | rounds (tok/s) | median | range | ratio |
|---|---|---:|---:|---:|---:|
| Q4_0 | llama | 29,229.5, 29,073.6, 29,410.3, 29,230.9, 29,288.6 | 29,230.9 | 29,073.6–29,410.3 | 1.0000× |
| | **current** | 28,773.1, 28,745.8, 28,804.3, 28,362.9, 28,725.2 | **28,745.8** | 28,362.9–28,804.3 | **0.9834×** |
| | generic | 11,872.3, 12,040.8, 12,014.4, 11,953.1, 12,124.8 | 12,014.4 | 11,872.3–12,124.8 | 0.4110× |
| Q4_K_M | llama | 27,935.8, 28,137.3, 27,799.1, 28,255.4, 28,197.8 | 28,137.3 | 27,799.1–28,255.4 | 1.0000× |
| | **current** | 27,073.2, 26,937.5, 26,884.5, 26,930.7, 26,835.8 | **26,930.7** | 26,835.8–27,073.2 | **0.9571×** |
| | generic | 9,699.1, 9,617.8, 9,624.0, 9,589.1, 9,635.8 | 9,624.0 | 9,589.1–9,699.1 | 0.3420× |
| Q5_K_M | llama | 27,916.8, 27,688.0, 27,819.4, 27,556.1, 27,623.5 | 27,688.0 | 27,556.1–27,916.8 | 1.0000× |
| | **current** | 31,366.8, 31,672.9, 32,085.4, 31,744.8, 31,629.7 | **31,672.9** | 31,366.8–32,085.4 | **1.1439×** |
| | generic | 6,969.7, 7,022.0, 6,987.2, 6,995.9, 7,004.9 | 6,995.9 | 6,969.7–7,022.0 | 0.2527× |

P0 → final: Q4_0 **1.855×**, Q4_K_M **1.802×**, Q5_K_M **3.357×**; current/generic **2.39× /
2.80× / 4.53×**. Generic medians are unchanged from P0 (12,014 vs 11,970; 9,624 vs 9,654; 6,996
vs 6,996), so the gain comes from the P1/P2 tail paths, not from a generic-path change. The P0
and final llama medians differ by <1.5 % (session), and each bar uses its own session's llama.

**P1-only control** (`MINFER_MMQ_Q80_PAD48=0`, 5 rounds, 2 cells; `/tmp/bench-1068-nopanel/`):
Q4_K_M 26,771.7 vs llama 27,832.6 = **0.9619×**; Q5_K_M 31,231.1 vs 27,639.6 = **1.1299×**.
P2's contribution is therefore small (±1 % session variation: 0.9619 vs 0.9571; 1.1299 vs
1.1439). P1 carries the win, and P2 is kept for the K=896 q8_0 attn_v coverage at low risk. P3
(tail producer fusion) is not needed to meet the pre-registered bars; the residual Q4_0/Q4_K_M
1.7 %/4.3 % gap vs llama is recorded in #1074 along with the A2000 residual.

## 4. A2000 cross-check

`nuc11btmi7`, A2000 (12 GB, `sm_86`, CUDA 12.8.93), same fixture, 5 rounds, f16 KV, llama
`034cb5b0…` (`ca3d5a3e1`), minfer `029e719e…`; 45 rounds, `bar_misses=3` (the three 0.95 ratios below):

| cell | llama med (range) | current med (range) | ratio | generic med | current/generic | pre-#1068 (record 186) |
|---|---:|---:|---:|---:|---:|---:|
| Q4_0 | 17,175.1 (17,101.2–17,314.7) | 15,099.9 (14,980.2–15,191.3) | **0.8792×** | 6,553.7 | 2.30× | 0.4701× (7,861.6) |
| Q4_K_M | 16,212.5 (16,124.0–16,259.5) | 14,190.1 (14,171.4–14,239.8) | **0.8753×** | 5,113.0 | 2.78× | not measured (record-183 generic 0.530×) |
| Q5_K_M | 15,795.6 (15,730.6–15,873.8) | 14,640.2 (14,600.4–14,705.3) | **0.9269×** | 3,581.2 | 4.09× | 0.3022× (4,707.4) |

A2000 improved 1.92× (Q4_0) and 3.11× (Q5_K_M) over record 186 and is 2.3–4.1× over the generic
control, but it remains 7.3–12.5 % behind llama: the 0.95 bar is missed on this box while GB10
passes. Candidate causes are tail groups staying out of producer fusion/mode-2 (standalone A
prepass; A2000's full-256 Q4_0 raw cell is 1.039× llama), `walign=8` for Q4_0/Q5_0, q5_0/q5_1
raw tail decode, and q8_0 panel tail on half the attn_v layers. Tracked in
[#1074](https://github.com/yusiwen/minfer/issues/1074); the two boxes' greedy identities match
(§5). A2000's full `cuda_prefill_mmq_parity` passed on this binary (CUDA 12.8, sm_86).

## 5. Correctness, regression and gates

- **Tail parity** (same `cuda_prefill_mmq_parity`, existing test count unchanged): for
  `(od,id,nt)` in `(70,896,33)`, `(128,896,70)`, `(70,288,33)`, `(128,640,70)`, all four legacy
  types' raw-NB output is **bit-identical** to generic inside the 1e-3 host-reference gate. Q8_0
  panel output is bit-identical to generic and has the `cuda_mmq_q80_panel` counter >0; the
  legacy liveness counter is >0. Full-256 shapes still pass and keep the existing bitwise Q8_0
  panel/raw and legacy raw/generic assertions.
- **Mutations**: (1) changing the legacy tail gate back to `(id/32)%8==0` makes the parity test fail
  at `legacy raw-NB path did not run on the tail shape 896x70 (q4_0)`; (2) changing the q8_0 panel
  gate back to `(id/32)%8==0` makes it fail at `q8_0 panel path did not run on the tail shape
  896x70`; both restored, the test passes (`7.28 s`). The first implementation also deliberately
  hit the `cudaErrorMisalignedAddress` on the unaligned uint4 staging, which is why `walign` exists.
- **Greedy identity** (fixture; 155 prompt tokens, 20 greedy tokens, `--greedy --seed 42`):
  0.5B Q4_0 current == generic (`c2d974c5…`), Q4_K_M and Q5_K_M current == generic
  (`581f1aff…`) on both GB10 and A2000.
- **0.6B/7B regression guard** (fixture `1068-regression-gb10.toml`; pre-#1068 `bd2274b7…` vs
  `3c9fdd4d…`, 5 alternating rounds): Q4_0 0.9946×, Q4_1 0.9979×, Q5_0 1.0085×, Q5_1 1.0031×,
  Q5_K_M 0.9942×, 7B Q4_0 0.9938× — all within 1 % and all ≥0.99 bars pass.
- **GB10 full CUDA suite**: engine lib **687 / 0 / 22**, all targets **901 / 0 / 63** (unchanged
  count — assertions were added to the existing parity test); `/tmp/a845/1068-gb10-suite.log`.
- **A2000**: parity passed; fixture + identity passed except the three 0.95 performance bars;
  2080 Ti was not re-run (Turing `mmq=false`, no raw-NB/panel path changed; the parity test skips
  pre-sm_80) and its suite count is unchanged. Full A2000 suite was not re-run for this ticket;
  the targeted parity covers the new code on CUDA 12.8/sm_86.
- **Docs/harness gates**: `bench_matrix.py --selftest` parses both new fixtures (0 failures); all
  doc/ADR/anchor/hash/status checks and the book-link check pass (record 194 is linked from
  index/SUMMARY/campaign). No cargo test count moved; no baseline ledger update.

## 6. Scope, limits and follow-ups

- No default, gate, format or layout contract change; no new resident weight planes. Q5_K/Q4_K/
  Q6_K non-256 tails and non-32-multiple K remain on the generic path (out of scope; no cached
  0.5B tensor needs them). Q4_1 has no 0.5B cached model but is covered by the parity tail shapes.
- GB10 bars all pass; the ≥1.0× target holds for Q5_K_M only (Q4_0 0.983×, Q4_K_M 0.957×). P3
  (tail producer fusion) was not implemented; if pursued it should re-run GB10 and the A2000
  residual together.
- A2000 remains below the 0.95 bar (0.875–0.927×) despite the 1.9–3.1× improvement; follow-up
  [#1074](https://github.com/yusiwen/minfer/issues/1074). #1069/#1070/#1071/#1072 are unaffected.
- Artifacts: `/tmp/bench-1068-p0/`, `/tmp/bench-1068-p1/`, `/tmp/bench-1068-p1-id/`,
  `/tmp/bench-1068-nopanel/`, `/tmp/bench-1068-reg/`, `/tmp/bench-1068-a2000/` (summary/rounds/
  logs/binaries) and `/tmp/a845/1068-*`.

<- [193 · #1067 GB10 7B Q8_0 ratio](./193-gb10-7b-q80-ratio.md) · [Index](./index.md) ·
[#1068](https://github.com/yusiwen/minfer/issues/1068) · [#1074](https://github.com/yusiwen/minfer/issues/1074)
