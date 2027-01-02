# 222 · #848 — hd-128 packed Q8_0 decode takes the 4-warp hybrid body (LANDED)

> **Result**: at hd 128 (Qwen3-0.6B Q8_0), the packed Q8_0 decode now runs a packed sibling of
> the f16 4-warp hybrid body when the split's rows-per-warp reaches `H4W_MIN_RPW` (`rpw >= 16`,
> `nkv >= 1921`) — the same geometry rule the f16 arm uses — instead of the 1-warp body it was
> stuck on. In the formal GB10 window (5 strict alternating rounds × 3 reps, `--strict-bars`
> exit 0, **12/12 bars**): Qwen3-0.6B Q8_0 depth-2048 decode rises **218.57 → 239.28 tok/s =
> 1.0948× baseline**, and the same-geometry `q8_0/f16` throughput ratio at depth 2048 moves
> from **0.9777×** (q8_0 2.3 % slower) to **1.0666×** (q8_0 6.7 % faster). Per layer the
> q8_0 attention stream falls **44.48–44.58 → 30.53–30.62 µs** (1-warp 42.1–42.3 + combine 2.18 →
> dud 0.80 + packed hybrid 27.49–27.58 + combine 2.24); the packed hybrid is **1.43× faster than
> the f16 hybrid** (39.39 µs/layer) because it reads half the bytes with the `__dp4a` K dot.
> Prefill is a different mechanism and is unchanged: `q8_0/f16` pp2048 stays **0.9515×**
> baseline → **0.9561×** candidate. The change is a **tolerance class** (2998-token prompt,
> 8 greedy decode steps at nkv 2999–3006: max |Δlogit| **0.506484** vs the baseline q8_0 body,
> argmax 8/8, greedy identical; f16 arm bitwise identical; packed-vs-f16 max |Δ| 3.5 class), and
> the kernel-level parity gate pins the hybrid body at **1.2e-6** vs the CPU reference at
> `nkv = 1921` (the first nkv that opens the hybrid gate).
> **Bar** (pre-registered on [#848](https://github.com/yusiwen/minfer/issues/848), 2026-12-28, in
> a comment posted before the candidate was measured; fixture `scripts/bench_cells/848-gb10.toml`
> committed at `85596ab`): q8_0 depth-2048 decode candidate/baseline **≥ 1.02**; candidate
> q8_0/f16 throughput at depth 2048 **≥ 0.99** (latency ≤ 1.010; baseline 0.9777); q8_0 attention
> partial+combine **≤ 41.0 µs/layer** (baseline 44.26–44.48); controls ≥ 0.99; tolerance class;
> bitwise identity on unchanged paths. Verdict: **MET** on every bar — step **1.0948×**, ratio
> **1.0666×**, kernel **30.53–30.62 µs/layer**.
> **Commit**: code `4dc6419`; fixture `85596ab`. **Date**: 2026-12-28.
> **Box**: `dgxspark` (aarch64, GB10 sm_121, 48 SMs, CUDA 13.0, Rust 1.100.1); baseline binary
> `ff81f03f…` (master `9bd53c3`), candidate `988b70b5…` (code `4dc6419`).

## 1. Background — where things stood

At hd 128 all 32 lanes of the 1-warp split body are already live (32 × 4 dims = 128), so the
hd-64 four-cells-per-warp lever (#847, record 112) does nothing here. The f16 arm has a second
body: `gqa_attn_split_partial_hybrid`, a 4-warp fattn-vec-style kernel that owns the split when
`rpw = ceil(ceil(nkv/32)/4) >= 16` (nkv ≥ 1921). Both kernels launch with static grids and
self-gate on the device-side nkv (the 1-warp launch early-exits in 0.80 µs when the hybrid owns
the split). The packed Q8_0 arm kept `rpw_gate = 0` and ran only the 1-warp body, because
`attn_split_h4w_body` took `const __half*`.

Record [114](./114-c4-packed-q8-kv-hd128-column.md) measured the hd-128 column and said the
geometry was worth **≤ 0.9 %** of a decode step (2.5 µs/layer against a 6.3 ms step at
2026-11-25, and it assumed the packed hybrid would run at f16-hybrid speed). #848 asked for the
packed sibling and a same-geometry A/B rather than a reprint of the 2026-09-27 pair.

Baseline calibration here (master `9bd53c3`, binary `ff81f03f…`, GB10, 2026-12-28; Qwen3-0.6B
Q8_0, `bench -p 2048 -n 128 -r 3 --n-ctx 4096`, nkv 2049, rpw 17):

| measurement | baseline |
|---|---:|
| f16 KV: 1-warp dud + hybrid + combine | 0.80 + **39.39** + 2.18 = **42.37 µs/layer** |
| q8_0 KV: 1-warp + combine | **42.08–42.30** + 2.18 = **44.26–44.48 µs/layer** |
| decode depth 2048, f16 / q8_0 | **224.49 / 219.48 tok/s** (q8_0/f16 throughput 0.9777; latency 1.0228) |
| prefill pp2048, f16 / q8_0 | **28 392.22 / 26 982.82 tok/s** (0.9504 throughput; latency 1.0522) |

## 2. Principle — the GPU mechanism

`attn_split_h4w_body` splits a split's rows across **4 warps** (each owning `rpw` rows), and
within a warp across **4 subgroups of 8 lanes**. Each lane owns a 16-dim slice (`t = lane & 7`,
dims `[16t, 16t+16)`), so an 8-lane subgroup covers all 128 dims of one row, and the block
epilogue LSE-merges the 4 warps × 4 subgroups into the single `(mx, S, oc)` partial the combine
reads. The packed sibling keeps every one of those decisions and changes only the K/V loads:

- **16 dims = one half of one Q8_0 block.** A block is 32 elements in 34 bytes (`f16 d; i8
  qs[32]`), so a lane's 16 dims are contiguous in one block half and share its f16 scale;
  `h4w_kv16_q8_0_packed` loads 8 two-byte words (`WIDE`, #202) or 16 bytes and one scale.
- **The `__dp4a` K dot is per-block, shared by two lanes.** The query's 32-element block spans
  lanes `t = 2b` and `2b+1` of a subgroup; one `__shfl_xor_sync(..., 1, 8)` gives both the
  block's `amax`, each lane quantizes its 16 query values (`h4w_q8_0_pack4`), and the row dot is
  four `__dp4a` ops against the packed K quants times `d_q * d_k`, then the 8-lane subgroup sum.
  The convert arm (`Q8DP4A=false`) dequantizes K in float instead; `Q8WIDE` covers the V loads
  too, so `MINFER_NO_DP4A_Q8_KV=1` / `MINFER_NO_Q8_KV_WIDE=1` keep one geometry.
- **V dequantizes through `kv4<Q8_0>`'s arithmetic** (`d * (signed char) q`) and accumulates in
  f32 exactly as the f16 body does.

Why the packed hybrid is much faster than the f16 hybrid: at depth 2048 the attention stream
reads 2 × 2049 × 8 × 128 × 2 B = 8.4 MB/layer for f16 against 4.5 MB/layer for packed. The
f16 hybrid is near the bandwidth wall (39.4 µs → ~213 GB/s), while the packed hybrid runs
27.5 µs for 4.5 MB (~162 GB/s) with fewer K-dot instructions. The packed arm therefore gains
more from the geometry than f16 ever did, and the step moves by ~9 %, not the ≤ 0.9 % record 114
estimated from the f16 body's price.

## 3. Implementation

### 3.1 Key code

- `src/cuda/kernels/attention_decode.cu`: new `h4w_kv16_q8_0_packed<WIDE>`, `h4w_unpack_q8_4`,
  `h4w_v16_q8_0_packed<WIDE>`, `h4w_q8_0_pack4`; new `attn_split_h4w_body_q8_0<MAP, Q8DP4A,
  Q8WIDE>` and `gqa_attn_split_partial_hybrid_q8_0<CAUSAL, MAP, Q8DP4A, Q8WIDE>`; the existing
  `gqa_attn_split_partial<Q8_0, ...>` launches now take `gate = (hd == 128) ? H4W_MIN_RPW : 0`
  and the launcher adds the 9 packed-hybrid launches (3 modes × 3 dp4a/wide variants) when
  `hd == 128`; the f16/f32 arms and hd 64 are untouched. Launch sites: 190 → **199**.
- `src/graph/cuda_backend/tests/kv.rs`: new `cuda_q8_0_hd128_long_context_hybrid_parity` —
  `nkv = 1921` (`chunk = 61`, `rpw = 16`), explicit span `[0, 1921)`, query values ±1
  (Q8_0-representable, so the dp4a query quantize is exact) against the CPU reference over the
  unpacked cells; measured max |Δ| **1.2e-6**.
- `src/cuda/issue162_tests/sites.rs`: the 9 new sites' driver arms (hd 128 × 3 modes × 3
  variants); `tests/fixtures/cuda_launch_sites.tsv` regenerated (199 sites).
- Tests/gates: `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml` +1 CUDA-gated test
  (GB10 engine lib 724/0/23, all targets 938/0/64).
- Fixture `scripts/bench_cells/848-gb10.toml` (pre-registered `85596ab`); record 114 gets a
  dated note pointing here; SUPPORT-MATRIX/KV-CACHE-DESIGN hd-128 ratios updated; campaign,
  CUDA_OPTIMIZATION, CUDA-BACKEND-DESIGN, walkthrough 15 (pin + prose) and tutorial 05 anchor.

### 3.2 Pitfalls

- **The query quantize is shared by two lanes.** A lane's 16 dims are half of a 32-element
  block, so the block's `amax` lives on two lanes; the xor-1 shuffle is required or each lane
  would quantize against half the block.
- **The 1-warp launch must carry the gate.** With `rpw_gate = 0` both kernels write the same
  partial buffer for nkv ≥ 1921; the launch now passes `H4W_MIN_RPW` so the 1-warp kernel
  early-exits when the hybrid owns the split (the f16 arm's dual-kernel contract).
- **The 16-dim block layout matches `kv4<Q8_0>`'s arithmetic, not the converter's.** The gate
  can only be pinned at `nkv ≥ 1921`; below that the 1-warp body runs and a broken hybrid body
  would pass silently. The parity test therefore sits at `nkv = 1921`, the first nkv that opens
  the gate, and a mutation of the hybrid body must fail it.
- **The f16 hybrid is the wrong speed model.** Record 114's ≤ 0.9 % estimate priced the packed
  hybrid at the f16 body's 39.4 µs; it runs at 27.5 µs because it halves the bytes and uses
  dp4a. Same-geometry A/Bs need the measured body, not the sibling's number.

## 4. Verification

- **New gate (GB10 and RTX A2000):** `cuda_q8_0_hd128_long_context_hybrid_parity` — `nkv = 1921`
  (`chunk = 61`, `rpw = 16`, the first nkv that opens the hybrid gate), explicit span `[0, 1921)`,
  query values ±1 (Q8_0-representable, so the per-block query quantize is exact), compared against
  the CPU reference over the cells unpacked from the device's own packed region: **1 / 0** on both
  boxes, measured max |Δ| **1.2325e-6** on GB10 (**9.5242e-9** on A2000).
- **Full CUDA suite:** GB10 `scripts/cuda_test.sh --no-fail-fast` **938 / 0 / 64** all targets
  (engine lib **724 / 0 / 23**; CLI bin 168 / 0 / 35, integration 46 / 0 / 6); A2000 **940 / 0 / 65**
  (lib **726 / 0 / 24**).
- **Real-model gates:** `FEATURES=cuda scripts/real_model_gates.sh` **35 / 0** on both the 0.5B and
  Qwen3-0.6B Q8_0 configurations, on both boxes.
- **Packed tolerance gate:** the ignored lib gate `a_packed_kv_cache_answers_like_the_f32_one` runs
  on Qwen2.5-0.5B and, with `MINFER_C4_MODEL` = Qwen3-0.6B Q8_0, on Qwen3-0.6B. On GB10, the default
  0.5B model and the Qwen3-0.6B Q8_0 override (via `MINFER_C4_MODEL`) both pass 1/0: CUDA arm
  max |Δlogit| 2.475 (9/9 greedy) and 1.521 (9/9). On A2000 the 0.5B default passes 1/0 (CUDA max 2.509,
  9/9), while the Qwen3 override fails in its **CPU** arm (a pre-existing near-tie continuation flip
  at step 2, max |Δ| 18.96; the CPU path is untouched by #848 and filed as
  [#1157](https://github.com/yusiwen/minfer/issues/1157); fixed in
  [record 242](./242-c4-packed-kv-pre-divergence-window.md)).
- **compute-sanitizer memcheck:** the new hybrid parity test and `cuda_kv_q8_0_roundtrip_attn`,
  **0 errors** on both boxes (1/0 each).
- **issue162:** `MINFER_TEST_ISSUE162=1 scripts/cuda_test.sh issue162` **5 / 0** on both boxes;
  launch sites **199 / 199** (`check_cuda_launch_returns.py --check-fixture` exit 0), the 9 new
  packed-hybrid sites driven by `sites.rs`.
- **`bench_matrix.py --selftest`:** 71 PASS / 0 FAIL (unchanged).
- **Tolerance calibration** (formal binaries, Qwen3-0.6B Q8_0, 2998-token prompt, 8 greedy decode
  steps at nkv 2999–3006 → `rpw = 24`, so the hybrid owns every decode step): baseline q8_0 vs
  candidate q8_0: prefill max |Δ| **0**, decode max |Δlogit| **0.506484** (step 3005), argmax
  **8/8**, greedy text identical (25 chars); baseline f16 vs candidate f16: max |Δ| **0** (bitwise
  identical, the f16 path is untouched); candidate f16 vs candidate q8_0: 3.526, 8/8, identical;
  baseline f16 vs baseline q8_0: 3.529, 8/8, identical (the packed KV format's own class, unchanged).
- **Formal window:** `scripts/bench_cells/848-gb10.toml`, `/tmp/bench-848`, `--strict-bars` exit 0,
  0 command/provenance/identity failures, **12/12 bars**, 3/3 identities identical.
- **Mutation evidence** (each applied alone to `src/cuda/kernels/attention_decode.cu`, rebuilt and
  run through the parity filter, then reverted): M1 swaps the lane's block half (`16 * t` →
  `16 * (t ^ 1)`) → test **FAILED**; M2 halves the Q8_0 block scale in `h4w_kv16_q8_0_packed` →
  test **FAILED**; M3 drops warp 3 from the 4-warp epilogue sum (`w2 < 4` → `w2 < 3`) → test
  **FAILED**. All three exited 101.
- **A2000 smoke (nuc11, CUDA 12.8, A2000 pinned):** Qwen3-0.6B Q8_0 depth-2048 q8_0 KV **146.88 → 172.03 tok/s = 1.1712×**, f16 KV control 168.55 → 168.42 = 0.9992×, pp2048 q8_0 control 13,388.3 → 13,394.7 = 1.0005×; the A2000 depth ratio q8_0/f16 moves from 0.8714× to 1.0214×.
- **Full evidence:** `/tmp/bench-848` (`summary.md`/`summary.json`), nsys captures
  `/tmp/848/nsys2/post-*`, tolerance dumps `/tmp/848/dump/`, A2000 logs on nuc11 under
  `/tmp/848-nuc11-*`; binaries `/tmp/848/bin/minfer-{base,cand}`.

## 5. Results

### 5.1 Kernel medians (GB10, Qwen3-0.6B Q8_0, `bench -p 2048 -n 128 -r 3 --n-ctx 4096`, nsys medians of 21,504 (baseline) / 25,088 (candidate) instances, two captures per arm)

| arm | dud 1-warp | partial | combine | total (µs/layer) |
|---|---:|---:|---:|---:|
| f16 baseline | 0.80 | 39.36–39.49 (hybrid) | 2.18–2.21 | **42.34–42.50** |
| f16 candidate | 0.80 | 39.52 (hybrid) | 2.21 | 42.53 |
| q8_0 baseline | — | 42.27–42.37 (1-warp) | 2.21 | **44.48–44.58** |
| **q8_0 candidate** | 0.80 | **27.49–27.58 (packed hybrid)** | 2.24 | **30.53–30.62** |

The packed hybrid is **1.44× faster than the f16 hybrid** (27.5 vs 39.4 µs/layer): it reads half
the bytes (4.5 vs 8.4 MB of K+V per layer at nkv 2049) and its K dot is four `__dp4a` ops instead
of 16 half-converts + FMAs. Candidate q8_0 attention total is **30.53–30.62 µs/layer**, 1.45–1.46×
the baseline 44.48–44.58, and 1.39× *faster* than the f16 arm's 42.4–42.5.

### 5.2 Formal GB10 A/B window (`scripts/bench_cells/848-gb10.toml`, 5 rounds × 3 reps unless noted; medians)

| cell | base_f16 | base_q80 | cand_f16 | cand_q80 | cand_q80/base_q80 | cand_q80/cand_f16 | bar |
|---|---:|---:|---:|---:|---:|---:|---|
| **06B Q8_0 p2048** | 223.99 | 218.57 | 224.34 | **239.28** | **1.0948×** | **1.0666×** | ≥1.02 / ≥0.99 — **PASS** |
| 06B Q8_0 pp2048 | 28,236.9 | 26,868.2 | 28,124.9 | 26,888.9 | 1.0008× | 0.9561× | ≥0.99 / ≥0.93 — PASS |
| 06B Q8_0 tg128 (empty KV) | 296.84 | 291.60 | 296.69 | 289.25 | 0.9919× (not sep.) | 0.9750× | ≥0.99 — PASS |

Controls (candidate/baseline, f16 KV): 0.5B Q4_K_M tg128 **0.9995×**, Qwen3-0.6B Q4_K_M tg128
**1.0006×**, 7B Q4_K_M tg128 **1.0002×**, 14B Q4_K_M tg128 **0.9966×** (none separated). Identity:
Qwen3-0.6B Q4_K_M `d3636ae6…` (134 tokens), Qwen3-0.6B Q8_0 with q8_0 KV `b30ed8a6…` (134 tokens —
nkv ≈ 155 < 1921, so the unchanged 1-warp body owns it), Qwen2.5-7B Q4_K_M `03791cfc…` (155 tokens)
— all identical in both arms.

**The four hd-128 ratios the book quotes (#842), re-measured on this tree:**

| pair | baseline | candidate |
|---|---:|---:|
| decode q8_0/f16 throughput (latency) | 0.9758× (1.0248×) | **1.0666× (0.9376×)** |
| prefill q8_0/f16 throughput (latency) | 0.9515× (1.0509×) | 0.9561× (1.0460×) |

The 0.9777× baseline in the Result and §1 is the separate calibration run; the formal-window
baseline above is 0.9758×, so the same-window move is 0.9758× → 1.0666×.

Decode now has **q8_0 ahead of f16 at depth 2048** (239.28 vs 224.34 tok/s); prefill stays a
packed-staging cost (the FA tile staging, record 116) and is unchanged in kind. Record
[114](./114-c4-packed-q8-kv-hd128-column.md) gets a dated note; #842 gets the new numbers.

## 6. Lessons

1. **Do not price a sibling body at the other format's speed.** Record 114 estimated the geometry
   at ≤ 0.9 % of a step by assuming the packed hybrid would run at the f16 hybrid's 39.4 µs. It
   runs at 27.5 µs (half the bytes, `__dp4a`), so the lever is **9.1 %** of the step, 10× the
   estimate. The measurement is the only estimate that transfers.
2. **Same geometry turns a format comparison into a format answer.** With both arms on the hybrid,
   the hd-128 depth-2048 `q8_0/f16` ratio moved from 0.976× to **1.067×**: the packed cache is
   faster than f16 decode at depth once it is not handicapped by the 1-warp body. Prefill keeps
   its 1.05× latency cost (staging), so the format trade is now explicit: decode win, prefill
   cost, 1.88× smaller regions.
3. **A lane's 16 dims are a half-block.** The h4w lane slices (16 dims) align with Q8_0 block
   halves, which is what makes a packed sibling possible at all; the one complication is that the
   query's block quantize is shared by two lanes (xor-1 shuffle).
4. **Gate the test at the first nkv that opens the dispatch.** `nkv = 1921` (`rpw = 16`) is the
   boundary; below it the 1-warp body runs and a broken hybrid body would pass silently.
5. **Keep the 1-warp launch's gate on.** Both kernels target the same partial buffer; the early
   exit is the f16 arm's D3-4 contract and must be carried by the packed launcher too.

← [221 · #851: hd-64 f16/f32 decode attention four cells per warp](./221-hd64-elem-4cell-attention.md) · [Index](./index.md)
