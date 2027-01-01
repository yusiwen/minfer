# 228 · D3b (#1151) — Q4_K decode dense split-plane: 32-byte aligned qs chunks + LDG.256, bitwise

> **Result**: a registration-time sibling plane for Q4_K decode MMVQ — per row
> `[qs: nbe*128 B][sc: nbe*16 B]` at a 32-byte-aligned stride — makes every 64-element pair's 32 qs
> bytes one aligned 32-byte load (`LDG.E.ENL2.256` on sm_121) and its 16-byte header one `uint4`.
> The per-pair math and reduction order are the raw v2 / r8 kernels' verbatim, so the output is
> **bitwise** (microbench 112/112 launches memcmp-equal; `cuda_q4k_dpl_bitwise` six shapes
> dense-vs-raw; two greedy identities identical). Microbenchmark over the 112 Q4_K launches of a
> Qwen3-0.6B Q4_K_M token: **1,090.9 → 988.5 µs/token** (196.8 → 217.2 GB/s true, −9.4 %; `k`
> 67.5 → 50.4 µs = 1.34×, gate+up 1.11×, qkv 1.11×, q 1.12×, down 1.04×, o 1.02×), projected
> e2e ~1.04×. Formal GB10 A/B (5 alternating rounds × 3 reps, f16 KV, `n_ctx 4096`, zero plane
> skips): primary Qwen3-0.6B Q4_K_M tg128 **382.54 → 397.64 tok/s = 1.0395×** (bar ≥ 1.02 **PASS**,
> range 1.0376–1.0411×; 1.0675× llama); controls Qwen3 Q8_0 **1.0004×**, 0.5B Q4_K_M **1.0047×**,
> 7B Q4_K_M **1.0133×**, 14B Q4_K_M **1.0077×**, 0.6B pp2048 **1.0122×**, 7B pp512 **0.9997×** (bar
> ≥ 0.99, all PASS); 7/7 bars. The sibling plane costs **+214.7 MB** on 0.6B (112 planes after the
> shadowed-plane skip), **+3.12 GB** on 7B (140), **+6.41 GB** on 14B (192), **+29.6 MB** on 0.5B
> (12); `MINFER_Q4K_DPL=0` drops it. It is built only on the measured GB10 tier
> (`device_tier::q4k_dpl_available`): the A2000 7B smoke first measured a budget-order admission
> (69 partial planes, displacing 80 `q4k_dsc` + 42 q6_K planes into skips for an unproven gain) and
> rejected it, so A2000/Turing return at the tier gate and keep their plane set, Q4_K floor 2048
> and raw path (final smoke: identical 249 admitted / 7 skipped, **0.9983×** baseline, identity
> identical).
> **Commit**: merge `cfeca4a8` (PR [`#1173`](https://github.com/yusiwen/minfer/pull/1173)):
> fixture `6633f24c` (pre-registered GB10 A/B), code `80cb5f97` + `0d7be88b` (shadowed plane skip) +
> `ed04cf03` (rustfmt) + `23ab0222` (GB10 tier gate), A2000 fixture `a062e56f` + `d43951e7` (7B
> identity prompt count), docs `1c806138` + `cfeca4a8`. **ADR**:
> [0086](../adr/0086-the-q4k-decode-dense-split-plane-is-built-on-the-measured-gb10-tier-only.md)
> (the plane is built on the measured GB10 tier only; shadowed tensors build none). **Date**: 2026-12-29. **Box**:
> `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.11) and `nuc11btmi7` (x86_64, RTX
> A2000 12 GB sm_86, CUDA 12.8.93, driver 595.112.13) for the tier-gate smoke. **llama.cpp**:
> `ca3d5a3e1`. **Issue**: [#1151](https://github.com/yusiwen/minfer/issues/1151) (follow-up to
> #1143, record 220).

## 1. Background — the last layout lever from record 220

Record 220 (#1143) closed the Q4_K `od=1024` geometry search negative: every block/warp/load-shape
rearrangement of the raw 144-byte super-block layout was measured and rejected. The only remaining
lever named there was **the layout itself**: the dense split-plane (dpl) follow-up #1151. The
precedent exists for q6_K: record 76 (D4-4 L1) turned the padded 224-byte q6_K row (which streamed
14 dead bytes per super-block) into `[ql][qh][sc][d]` planes. That moved ffn_down 176.5 → 212.9
GB/s, `lm_head` 208.3 → 250.0, and 14B tg128 +5.53 %, bitwise: "same values, same accumulation
order, only the memory map changed".

There is also a negative precedent that shapes the method: record 100 tried a **qs-only** plane in
front of the q4_K **prefill** BT kernel and measured **NULL** under an interleaved A/B. That BT
kernel was latency-bound at ~27 % memory SOL (Speed of Light), so 25–27 % fewer wasted sectors did
not convert. The lesson recorded there is the method rule this record follows: on dgxspark, every
kernel claim comes from interleaved / warmed captures, never sequential before/after.

For **decode** the situation differs by construction: decode MMVQ streams each weight byte once per
token at ~197 GB/s true on Q4_K (records 215/220), i.e. bandwidth-bound, so the raw layout's sector
waste and load count sit on the critical path. This record measures the dense layout **first** in a
standalone microbenchmark that replays a real model's launch sequence, before any crate wiring (the
D3b contract: microbench first, then pre-registration, then implementation).

## 2. Microbenchmark — 112 launches, 112/112 bitwise

Harness: `~/.cache/minfer/d3b/microbench.cu` (standalone, not part of the crate), GB10 sm_121,
CUDA 13.0, driver 580.196.11. It executes the **112 Q4_K launches per token** of Qwen3-0.6B Q4_K_M
in the real layer order — 14 mixed layers `[q, k, o, gate+up]` + 14 homogeneous layers `[qkv, o,
gate+up, down]` — over distinct synthetic Q4_K weights with the real per-token byte volumes
(66.06 MB `od=1024` group, 148.64 MB r8 group, 214.70 MB total). Baseline kernels are copied
verbatim from master `0b6b53c`; baseline captures reproduce record 220 within 1–3 % (`od=1024`
354.9 vs 357.2–360.2 µs; total 1,090.9 vs 1,073.8–1,080.4 µs). Timing uses `nsys profile -t cuda`
over 42 tokens (2 warm-up). `cuda_gpu_trace` rows are mapped to shapes by the layer pattern, and
baseline and candidate are captured 2–4 times interleaved.

**The layout.** Per row `[qs: nbe·128 B][sc: nbe·16 B]` at row stride `(nbe·144 + 31) & ~31`
(144 B of content per 256-element block, no pad bytes inside the row). A 64-element pair's 32 qs
bytes sit contiguously at `kbx·128 + c·32`; its 16-byte header (`d`, `dmin`, 12 scale bytes) at
`sc_row + kbx·16`. The raw layout instead reads the header and 32 qs bytes out of each 144-byte
block (two `uint4` loads for qs + several 2-byte/first-byte header reads).

**SASS.** `cuobjdump -sass` on the harness confirms the candidate kernels load one
`LDG.E.ENL2.256` (the 32-byte qs chunk) and one `LDG.E.128` (the header) per pair; the LDG count
per kernel drops 28 → 20 (`q4_k_q8_mmvq_v2` / `_r8` → `_dpl`).

| shape (launches/token) | baseline µs | dense µs | ratio | dense GB/s (true) |
|---|---:|---:|---:|---:|
| `k` 1024×1024 (14) | 67.5 | 50.4–50.9 | **1.34×** | 163.8 |
| `o` 1024×2048 (28) | 168.2 | 165.3 | 1.02× | 200.1 |
| `down` 1024×3072 (14) | 119.2 | 114.4 | 1.04× | 216.6 |
| `q` 2048×1024 (14) | 93.2 | 83.0–84.6 | 1.12× | 199.0 |
| `qkv` 4096×1024 (14) | 164.5 | 147.7 | 1.11× | 223.6 |
| `gate+up` 6144×1024 (28) | 478.3 | 428.2–430.0 | 1.11× | 230.5 |
| **`od=1024` group (56)** | 354.9 | 329.6 | 1.08× | **200.4** (record-215 basis 210.1) |
| **r8 group (56)** | 736.0 | 658.9 | 1.12× | **225.6** |
| **Q4_K total (112)** | 1,090.9 | 988.5 | **1.10×** | **217.2** (record-215 basis **227.7**) |

End-to-end projection: −102.4 µs on a ~2,584 µs token → **~1.040×** (the pre-registered e2e bar
≥ 1.02). The **`od=1024` group's 220 GB/s target is NOT reached**: 200.4 GB/s true (210.1 on the
record-215 accounting). The residual is attributed as follows. At the 249.4 GB/s streaming ceiling
and ~0.86 µs fixed cost per launch, 56 launches = 48 µs of launch overhead on top of 66.06 MB /
249.4 = 265 µs, which gives a physical ceiling of about **211 GB/s true** for that group's 56
launches. The remaining gap is launch geometry/fixed cost, not the load pattern; it stays tracked
on #1151.
(Both GB/s accountings are reported throughout, as pre-registered: "true" = decimal GB/s of
content bytes; record-215 basis multiplies by 249.4/236.4 ≈ 1.0486 to match the #1143 accounting.)

**Geometry sweep** (all bitwise against the baseline): half-warp rows R=2/4/8/16 (`hw`), half-warp
multi-pair (`hm`), warp-per-row R=4/8 (`wr`), one-row v2. Best per shape: `k` needs the half-warp
geometry (r8-dpl: 67.5 → 50.4 µs, 1.34×); `q`/`qkv`/`gate+up` tie or win slightly on it; `o`/`down`
prefer the one-row v2-dpl. Hence the dispatch table: `id <= 1024` → r8-dpl (npair ≤ 16, so the
half-warp shuffle reproduces the one-row warp tree bitwise — `k` included at `od=1024`, where the
raw r8 gate is off), `id > 1024` → v2-dpl.

**Decision rule** (posted on the issue before the candidate binary): if the formal e2e primary bar
(≥ 1.02) is missed, the plane does not land and a negative record is written; both kernel GB/s
accountings are reported; the `od=1024` residual stays tracked. The pre-registered fixture
`scripts/bench_cells/1151-gb10.toml` (`6633f24c`) and the bars/microbench comment were posted on
[#1151](https://github.com/yusiwen/minfer/issues/1151) ([microbench](https://github.com/yusiwen/minfer/issues/1151#issuecomment-8173670411),
[pre-registration](https://github.com/yusiwen/minfer/issues/1151#issuecomment-8173694262)) before the
candidate binary existed.

## 3. Implementation

- **Plane** (`CudaState::register_weight_q4k_dpl`, `src/cuda/methods/weights.rs`): per row
  `[qs: nbe*128 B][sc: nbe*16 B]`, row stride `dpl_row = (nbe*144 + 31) & ~31`; size `od * dpl_row`.
  Gated by `MINFER_Q4K_DPL` (default on), `id % 256 == 0`, an **exact** payload length
  `od * (id/256) * 144` (never a lower bound — the #165/ADR-0035 rule), the optional-plane budget
  (`plane_budget_ok("q4k_dpl", ...)`), the MatMul-consumer rule (#1116: embedding-only
  `token_embd.weight` gets none) and the **tier gate** (`device_tier::q4k_dpl_available`, GB10 only
  — §6). The plane map is keyed by the raw weight's device pointer and released with it
  (`release_weights` retain, like every other plane map).
- **Fused concat weights**: `blk.{i}.attn_qkv` / `blk.{i}.ffn_gu` are registered outside the
  per-tensor rule; a new shared `weight_reg::register_cuda_concat_weight` carries the Q6_K padded /
  raw / Q4_K dense branches for both loaders. Without it the qkv/gate+up shapes (the largest
  microbench gains) would have run raw.
- **Shadowed-plane skip** (`weight_reg::q4k_dpl_shadowed_names`): a Q4_K tensor whose `nt == 1`
  decode matmul is served by a fused concat would get a plane no decode matmul reads. The
  predicate mirrors the loaders' concat creation (`fuse_qkv` / `fuse_ffn`, layer on device, matching
  type + input dim, feed-forward network (FFN) `gate.ne[1] <= 16384`); the concat keeps its plane,
  the separate tensor keeps its raw weight and prefill planes. Removes **98 planes / 132.1 MB** on
  0.6B, **42 / 130.1 MB** on 7B, **168 / 4,317.5 MB** on 14B.
- **Kernels** (`src/cuda/kernels/mmvq_skipwrite.cu`): `q4_k_q8_mmvq_v2_dpl` (one row per block) and
  `q4_k_q8_mmvq_r8_dpl` (half-warp per row, 16 rows per 256-thread block); `get_scale_min_k4_dpl`
  decodes the 12 scale bytes out of the `uint4` header; the pair math and accumulation order are
  the raw v2/r8 kernels' verbatim. Two launchers with named launch sites
  (`launch:q4_k_q8_mmvq_v2_dpl`, `launch:q4_k_q8_mmvq_r8_dpl`); the launch-return audit fixture
  grows 199 → **201** sites.
- **Dispatch** (`src/cuda/methods/mmvq.rs` + `dispatch.rs`): a `q4_k_decode_dpl` helper shared by
  the one-row and r8 wrappers; a map hit launches the dense kernel and returns, a miss keeps the raw
  path (`MINFER_Q4K_DPL=0`, `id % 256 != 0`, budget skip, allocation failure). Pure table
  `CudaState::q4k_dpl_uses_r8(id) = id % 256 == 0 && id <= 1024`. `MINFER_NO_SMALL_ID_MMVQ=1` forces
  the one-row geometry (A/B control); `MINFER_MMVQ_V1=1` affects only the raw fallback, like
  q6_K's dpl path.
- **Config**: `MINFER_Q4K_DPL` (on unless `0`; GB10 tier only in practice), `scripts/env-vars.toml`
  home `docs/CUDA-BACKEND-DESIGN.md`; docs updated: nine MMQ gate flags / nine optional-plane
  classes, MEMORY-POLICY table row, CUDA_OPTIMIZATION env table, CUDA-TECH-PRIMER, GLOSSARY.
- **Tests** (3 new CUDA-gated + 1 platform-neutral; the extended `device_tier` and `config` tests too):
  `cuda::d38_probe_tests::cuda_q4k_dpl_bitwise` (six Qwen3-0.6B shapes, dense vs raw, with the tier
  gate asserted on non-GB10 and the test-only builder keeping the kernels bitwise-checked there);
  `cuda::plane_report_tests::the_q4k_dpl_plane_skips_and_admits_like_every_optional_plane` (budget
  skip/admit on GB10, tier gate on other tiers);
  `graph::cuda_backend::tests::q4k_dpl::cuda_q4k_dpl_shape_table`;
  `models::weight_reg::tests::q4k_dpl_skips_tensors_shadowed_by_a_fused_concat` (platform-neutral,
  both fusions + fuse-off controls + 7B nf 18944 + off-device layer); `device_tier::tests` pins
  `q4k_dpl_available`; `device_policy_knobs...` covers `MINFER_Q4K_DPL`.

## 4. Formal GB10 A/B and nsys

Fixture: `scripts/bench_cells/1151-gb10.toml` (`6633f24c`; identity prompt-count fix `d43951e7`),
7 cells + 2 identity cases + 2 nsys cases, 3 reps × 5 strict alternating rounds, f16 KV,
`n_ctx=4096`, default env, page cache evicted before the window. Output
`~/.cache/minfer/1151/bench`. Baseline = master `0b6b53c` binary (`763fd66a…`); candidate =
`23ab0222` binary (`6f91e25a…`); llama.cpp `ca3d5a3e1` (`ba18aeb9…`, seen in every run JSON).
`--strict-bars`: **7/7 bars pass**; command/provenance/identity/nsys failures 0;
`plane_skip_rounds` 0 (`strict_planes` true, `grep -c "optional weight plane .* skipped" logs/*.log`
= 0 across all 90 cell logs).

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B Q4_K_M `tg128` | 382.54 | **397.64** | 372.31 | **1.0395×** (1.0376–1.0411) | **1.0675×** | ≥1.02 — **PASS** |
| Qwen3-0.6B Q8_0 `tg128` | 294.63 | 294.79 | — | 1.0004× (0.9987–1.0007) | — | ≥0.99 — PASS |
| Qwen2.5-0.5B Q4_K_M `tg128` | 409.28 | 411.21 | 397.88 | 1.0047× (1.0031–1.0057) | 1.0337× | ≥0.99 — PASS |
| Qwen2.5-7B Q4_K_M `tg128` | 54.25 | 54.94 | 48.34 | 1.0133× (1.0114–1.0142) | 1.1370× | ≥0.99 — PASS |
| Qwen2.5-14B Q4_K_M `tg128` | 25.84 | 26.13 | 24.59 | 1.0077× (1.0050–1.0179) | 1.0634× | ≥0.99 — PASS |
| Qwen3-0.6B Q4_K_M `pp2048` | 29,171 | 29,386 | — | 1.0122× (0.9977–1.0195) | — | ≥0.99 — PASS |
| Qwen2.5-7B Q4_K_M `pp512` | 4,211.8 | 4,217.2 | — | 0.9997× (0.9898–1.0154) | — | ≥0.99 — PASS |

**Identity** (134-token prompt × 20 greedy tokens): Qwen3-0.6B Q4_K_M identical
(`d3636ae6…`, 134 tokens); Qwen2.5-7B Q4_K_M identical (`03791cfc…`, 155 tokens; Qwen2.5's
ChatML template adds its default system prompt, and the fixture's `expected_prompt_tokens = 155`
records that). The dense kernels are bitwise by construction (`cuda_q4k_dpl_bitwise` six shapes),
so the identity adds no new tolerance class.

**nsys census** (`graph_trace="node"`, `bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`; 34
nt==1 forwards): both cases PASS, launch totals 14,518 in both; the dense kernels replace the raw
ones 1:1:

| case | `q4_k_q8_mmvq_v2` | `_r8` | `_v2_dpl` | `_r8_dpl` |
|---|---:|---:|---:|---:|
| baseline | 1,904 | 1,904 | 0 | 0 |
| candidate | 0 | 0 | **1,428** (o 28, down 14 / token) | **2,380** (k 14, q 14, qkv 14, gate+up 28 / token) |

The 0.6B data-plane evidence: Qwen3-0.6B Q4_K_M decode admits 367 optional planes (q4k_dpl 112,
q4k_dsc 168, q6k_dpl/dsc/exp 29 each), 0 skipped; the `q4k_dpl` count is the 112 decode-consumed
shapes after the shadowed-plane skip (before it: 210).

**End-to-end reading against the microbench.** The Q4_K bytes per token are 214.70 MB. At the
microbench's launch geometry the dense kernels projected −102 µs/token ≈ +4.0 % on a 2.584 ms
token, and the formal primary reads **+3.95 %** (1.0395×). The 7B/14B Q4_K_M rows gain less in
relative terms (1.0133× / 1.0077×) because their Q4_K share of the token is smaller (Q6_K
v/down/output layers) and the baseline is already above parity. Qwen3 Q8_0 (same Q4_K decode but
Q8_0 weights dominate) is neutral at 1.0004×, as expected.

## 5. Memory and `Weights+planes`

`Weights+planes` is `memory_report.weights_bytes` (`minfer_memory_weights_bytes` after one tiny
request, `MINFER_CACHE_TYPE=f16`, `--n-ctx 4096`), excluding the key-value (KV) cache, the
activation pool, scratch and runtime overhead (record 204 §4; GB10 does not expose peak VRAM
through `nvidia-smi`). The load's own plan in `rounds.jsonl` (`optional_planes.load`) splits the
number **exactly** into `raw_bytes` and `used_bytes`:

| model | plan raw (B) | admitted planes (B) | `weights_bytes` (B) | GiB | `q4k_dpl` planes | Δ vs before |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 640,646,656 | 357,310,464 | 997,957,120 | 0.93 | 12 | +29.6 MB |
| Qwen3-0.6B Q4_K_M | 534,593,536 | 755,234,816 | 1,289,828,352 | 1.20 | 112 | +214.7 MB |
| Qwen2.5-7B Q4_K_M | 4,890,368,000 | 7,795,507,200 | 12,685,875,200 | 11.81 | 140 | +3.12 GB |
| Qwen2.5-14B Q4_K_M | 13,442,011,136 | 14,838,128,640 | 28,280,139,776 | 26.34 | 192 | +6.41 GB |

Measured with `minfer serve --n-ctx 4096 --n-slots 1` + one `max_tokens: 1` chat request and a
`/metrics` scrape per model, default env, zero skipped planes on all four loads. The `q4k_dpl`
plane is `od * ((nbe*144 + 31) & ~31)` per MatMul weight with `id % 256 == 0`; the 14B row is the
one where the shadowed-plane skip matters most: **4.32 GB** of planes for the separate q/k/v and
gate/up tensors the fused concats replace are not built (without the skip, 14B would carry 360
`q4k_dpl` planes / 10.72 GB instead of 192 / 6.41 GB).

## 6. A2000 — the tier gate, and why the budget-order attempt was rejected

The D3b brief expected A2000 to "budget-skip" the plane and keep its raw path and Q4_K floor 2048.
The first A2000 7B Q4_K_M smoke (`a062e56f`, before the tier gate) measured what the shared
optional-plane cap actually does. The plane is admitted tensor-by-tensor in registration order, so
on A2000 (cap 4.19 GB, already filled by the prefill/q6_K planes) the candidate admitted **69**
`q4k_dpl` planes and skipped **71**, displacing **80 `q4k_dsc` + 42 q6_K planes** into skips
(candidate 200 skipped vs baseline 7; admitted 196 vs 249). At A2000's Q4_K floor 2048 the only
decode consumers of the plane are o and down (42 of 112 launches), and the admitted planes
included the 70 id=1024 shapes that card never runs through MMVQ. The decode ratios were
0.9850 / 0.9957 / 0.9952 (median 0.9952×) and identity was identical: the smoke bar passed, but
the plane had silently traded A2000's prefill planes for an unproven gain.

**Fix**: `device_tier::q4k_dpl_available(tier)` is a pure predicate, the same pattern as
`decode_q4k_min_id`'s #1107 row. It is true only for the measured GB10 row (`Nvidia`, cap key 1210),
where the 32-byte qs load is one `LDG.E.ENL2.256`; false on Ampere (A2000), sm_120, Orin, Turing
and GENERIC. `CudaState` resolves it once at init; `register_weight_q4k_dpl` returns **before** the
budget query when false, so other tiers neither build the plane nor record a skip. A `#[cfg(test)]`
builder (`register_weight_q4k_dpl_for_test`) keeps the dense kernels bitwise-checked on non-GB10
tiers; `cuda_q4k_dpl_bitwise` asserts the tier gate there and `plane_report_tests` asserts that no
tally event is recorded. A future measurement on another tier extends the predicate, exactly as
#1107 extended the GB10 floor.

**Final A2000 smoke** (`scripts/bench_cells/1151-a2000.toml`, `a062e56f` + `d43951e7`, 7B Q4_K_M
tg128, 3 alternating rounds, f16 KV, CUDA 12.8.93): baseline **41.95** tok/s (42.16, 41.95, 41.81),
candidate **41.88** (41.88, 41.93, 41.52), **0.9983×** (bar ≥ 0.99 PASS, not separated); both arms
report the identical optional-plane set (**249 admitted / 7 skipped**: q4k_dsc 167, q6k_dpl 27,
q6k_dsc 28, q6k_exp 27; skipped families q4k_dsc, q6k_dpl, q6k_dsc, q6k_exp) with **no `q4k_dpl`
family anywhere**; greedy identity identical (`03791cfc…`, 155 tokens). Targeted A2000 tests:
`q4k_dpl` 4/4 (gate active, o/down dense bitwise via the test hook, id=1024 shapes skipped by the
floor), `cuda_small_id_mmvq` 2/2, `device_tier` 7/7, config 1/1; full A2000 suite **732 / 0 / 24**
engine lib (**946 / 0 / 65** all targets).

## 7. Verification

- **Fixture/selftest**: `python3 scripts/bench_matrix.py --selftest` — **92 PASS / 0 FAIL**; the
  GB10 config parses as 7 cells / 2 identity / 2 nsys with `require_zero_plane_skips = true`; the
  A2000 smoke as 1 cell / 1 identity with plane skips allowed (recorded).
- **Window**: exit 0 after the identity prompt-count fix (`d43951e7`). The first pass flagged
  155 != 134 on the 7B identity arms while the outputs were already identical; that was the fixture
  error, not an engine one. `checks` all zero (`command_failures` 0, `provenance_failures` 0,
  `identity_failures` 0, `nsys_expected_failures` 0, `bar_misses` 0, `plane_skip_rounds` 0,
  `strict_planes` true, `llama_build_commits_seen = ['ca3d5a3e1']`).
- **CUDA suite (GB10)**: `scripts/cuda_test.sh --no-fail-fast` — engine lib **730 / 0 / 23**, all
  targets **944 / 0 / 64** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6); +4 CUDA-gated tests.
- **CUDA suite (A2000)**: same wrapper on nuc11 — engine lib **732 / 0 / 24**, all targets
  **946 / 0 / 65**; +4 CUDA-gated tests (measured, not derived).
- **Real-model gates**: `FEATURES=cuda scripts/real_model_gates.sh` — **35 / 0** on the 0.5B
  configuration and **35 / 0** on the Qwen3-0.6B Q8_0 configuration (f16 KV).
- **issue162**: `MINFER_TEST_ISSUE162=1 cargo test --release --features cuda --lib cuda_issue162` —
  **5 / 0**; launch-site audit **201 / 201** sites (fixture regenerated, +2 dense launchers).
- **compute-sanitizer**: `--tool memcheck` on the `q4k_dpl` tests — 4 / 0, **0 errors** (six shapes,
  dense + raw kernels); the A2000 dense-kernel run under the same test hook is documented by the
  targeted test.
- **Doc gates** (run on the branch): links, line anchors, pins 16/16, anchor drift, hashes (0
  unexcused), counts, includes, code copies, citations/status, baselines, support matrix, env vars
  (108 production reads — 93 documented, 15 internal), build_book + book links/coverage, figures,
  dead-code annotations, `git diff --check` — all green; see the PR CI.
- **No tolerance class**: the dense kernels are bitwise (kernel-level memcmp, six-shape dense-vs-raw
  unit gate, two real-model greedy identities identical). The public claim is "bitwise vs the
  raw Q4_K decode path"; logits/KV stay in whatever class the surrounding Qwen3/Qwen2 decode graph
  already had.

## 8. README refresh, tolerance note and ledger

README Performance's four Q4_K_M rows are refreshed from this window (candidate `23ab0222` / binary
`6f91e25a…`; same-window llama `ca3d5a3e1` / `ba18aeb9…`; base `0b6b53c` / `763fd66a…`), with the
prefill columns unchanged from their earlier windows (record 216 for 0.5B/7B/14B; record 218 for
Qwen3-0.6B):

- Qwen2.5-0.5B Q4_K_M: decode **411.2** tok/s / **1.034×** (llama 397.9), `Weights+planes` **0.93
  GiB**;
- Qwen3-0.6B Q4_K_M: decode **397.6** / **1.068×** (llama 372.3), **1.20 GiB**;
- Qwen2.5-7B Q4_K_M: decode **54.9** / **1.137×** (llama 48.3), **11.81 GiB**;
- Qwen2.5-14B Q4_K_M: decode **26.1** / **1.063×** (llama 24.6), **26.34 GiB**.

The window note names the record-228 window for these four decode cells; the narrative moves 0.5B
from parity to ahead and updates the Qwen3-0.6B/7B/14B decode ratios; the tolerance note adds
#1151 as bitwise (no new tolerance class) and records the 7/7 verdict. `docs/assets/readme-performance.svg`
is regenerated from these medians (12 rows; axes unchanged at prefill 0.95–1.35 / decode 0.70–1.15;
record-228 footer; aria label/footer naming records 216/218/219/226/228; decode range now 0.98–1.14×)
and rendered in headless Chromium at 1120×1000 in light and dark (all rows, labels, parity lines
and footer lines fit). The campaign ledger gains the D3b row and the README-decode-ledger row;
`docs/cuda_optimization_steps/index.md` and `SUMMARY.md` gain record 228.

## 9. Scope, follow-ups, lessons

- **Scope**: one new optional plane (`q4k_dpl`, GB10 tier), two dense kernels + launchers, a
  dispatch table, a config flag, the concat registration helper + shadowed-plane skip, the device-
  tier predicate, ADR-0086, 4 new tests (3 CUDA-gated + 1 platform-neutral) + 2 extended (device_tier, config), one launch-site fixture regen (201), two benchmark fixtures
  (GB10 formal + A2000 smoke), docs (nine families/flags, MEMORY-POLICY row, env table, primer,
  glossary, README + SVG, campaign ledger, SUMMARY/index), record 228. No default kernel change on
  any non-GB10 tier and no change to prefill, attention, KV or Metal/CPU paths.
- **Decision**: [ADR-0086](../adr/0086-the-q4k-decode-dense-split-plane-is-built-on-the-measured-gb10-tier-only.md)
  records the tier gate + shadowed-plane admission and the alternatives (budget-order admission,
  sub-cap, opt-in, keeping shadowed planes, tolerance class).
- **Follow-ups**: the `od=1024` group's residual (200.4 vs the 220 GB/s target; ceiling ~211 true at
  56 launches) stays tracked on #1151; the next lever would be launch-count/geometry, not layout. A
  future measurement on another tier (e.g. Blackwell consumer sm_120, where the same 256-bit class
  exists) extends `device_tier::q4k_dpl_available`; the 0.6B/7B/14B Q8_0/Q5_K_M rows keep their
  existing windows (unchanged).
- **Lessons**:
  1. **Microbench first paid off.** The 112-launch replay predicted +4.0 % and the formal window
     read +3.95 %; it also produced the geometry table (r8-dpl for `id ≤ 1024`, v2-dpl above) and
     the `od=1024` ceiling arithmetic before a single line of crate code existed.
  2. **A shared budget needs an explicit priority.** The first A2000 smoke showed "budget gating"
     is sequential: a large new family admitted early displaces the measured prefill/q6_K planes
     later. A tier gate (the `decode_q4k_min_id` precedent) is both simpler and truthful: the
     plane is measured only on GB10, so only GB10 builds it; other tiers keep their plane set.
  3. **Fused concat weights are a second registration path.** `attn_qkv` / `ffn_gu` bypass
     `register_cuda_weight`; the shared `register_cuda_concat_weight` now carries the planes for
     both. The shadowed-plane skip then avoids 132 MB / 4.32 GB of planes for the tensors the
     concat replaces.
  4. **Identity fixtures need the model's template.** Qwen2.5's ChatML adds a system prompt
     (134 → 155 prompt tokens); the mismatch was caught by the smoke, not by the hash compare.
     Check `expected_prompt_tokens` per model family.

← [227 · #1069 + #1071: A2000 and Turing closure](./227-a2000-turing-closure.md) ·
[Index](./index.md) · [#1151](https://github.com/yusiwen/minfer/issues/1151)
