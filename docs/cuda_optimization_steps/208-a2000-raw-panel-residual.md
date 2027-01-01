# 208 · #1121 — A2000 7B Q8_0 raw-panel residual: 0.87× → 0.97× llama (aligned u32 read + raw skip-f32)

> **Result**: two changes close the #1121 target. (1) The raw Q8_0 panel read
> now uses **4-byte aligned `uint32` loads** — odd chunks load 8 words at
> `blk+2`, even chunks load 9 words at the 4-aligned block and shift the payload
> out — and writes the scale into `sds` directly from the staging thread, so the
> padded path and its sds loop are untouched. (2) `q80_panel_consumer_ready`
> accepts a planeless Q8_0 MatMul: the raw-panel layers now join the strict
> skip-f32 producer window (`fused_a_q80_panel`), so RMSNorm/SwiGLU/attention
> stop writing the f32 output there. On A2000 7B Q8_0 `pp512`: baseline
> **1,430.20** → candidate **1,583.75 tok/s = 0.9694× llama** (llama 1,633.70),
> +10.74 % over baseline, against pre-registered bars ≥1.03× baseline and
> ≥0.95× llama — **both pass**. Controls 7B Q4_K_M **0.9993×**, 7B Q5_K_M
> **1.0002×**, 0.6B Q8_0 `pp2048` **1.0012×**; greedy identity `a1cacc4a…`;
> `bar_misses=0`. GB10 padded regression: all five cells 0.9955–1.0025×, identity
> identical; A2000 parity and GB10 suite green. No new plane, env, config,
> format or memory; `MINFER_MMQ_Q80_PANEL=0` still opts out.
> **Date**: 2026-12-23. **Box**: `nuc11btmi7` (x86_64, A2000 12 GB, CUDA 12.8.93)
> and `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0). **Code**: `a1a4539`
> (base `6a2da6c`). **Fixture**: `scripts/bench_cells/1121-a2000.toml`.
> **Artifacts**: `/tmp/bench-1121-final`, `/tmp/bench-1121-skip`,
> `/tmp/bench-1121-gb10`, `/tmp/1121-*`. **Issue**:
> [#1121](https://github.com/yusiwen/minfer/issues/1121).

## 1. Attribution: the residual was the raw B read

`#1070` (record [207](./207-a2000-q80-raw-panel.md)) took A2000 7B Q8_0 `pp512`
from 0.29× to 0.8696× llama. nsys on the raw-panel master
(`MINFER_BENCH_WARMUP_MS=0`, per pass, same-session llama `ca3d5a3e1`):

| class | minfer (ms) | llama (ms) | delta |
|---|---:|---:|---:|
| Q8_0 matmul (`mmq_raw_wide_nt` / `mul_mat_q` + stream-K fixup) | 313.30 (193 calls) | 255.00 (193 calls) | **+58.30** |
| non-matmul (producers, norms, rope, adds, attention, embed) | 38.17 | 49.07 | −10.90 |
| **total** | **351.47** | **304.07** | **+47.40** |

- The gap is the **matmul kernel**, not producer overhead: minfer's non-matmul
  work is already 10.9 ms faster. There is **no `quantize_q8_0_a_swz`** in the
  profile. Mode-1 producer fusion already supplies the swz plane (MmqCache hit),
  so the issue's "separate f32 quantize pass" does not reproduce; only the f32
  writes remained (skip-f32, below).
- 0.6B Q8_0 forced raw vs padded panel (`MINFER_MMQ_Q80_FORCE_RAW`, experimental):
  panel kernel **89.21 vs 76.87 ms (+16.0 %)**; direct pp2048 **13,275 vs 14,154
  = 0.938×**. The naive raw read (mapping 1, 16 `u16` loads) was the residual.

## 2. Change

### 2.1 Aligned u32 raw load + staged scales (`mmq_raw.cu`)

The raw Q8_0 block is 34 bytes: scale f16 at +0, payload i8[32] at +2. When
`id` is a multiple of 64 (`nb32` even), a block start is 4-byte aligned:

- **odd chunk**: `blk+2` is 4-aligned → 8 `uint32` loads are the payload;
  scale is `*(uint16_t*)blk`.
- **even chunk**: `blk` is 4-aligned → 9 `uint32` loads cover scale + payload;
  payload words are `(w[i] >> 16) | (w[i+1] << 16)`, scale is `w[0] & 0xffff`.
  The 9th word reads the next block's scale bytes; it is always in-row because
  `nb32` is even.
- `nb32` odd keeps the old `u16`-pair fallback; tail shapes (`id=288`) still
  take it.
- The staging thread writes `sds[sg*128 + r] = make_float2(h2f(scale), 0)` with
  the payload, so the raw path no longer runs the scattered global-scale sds
  loop. The **padded instantiation and its sds loop are unchanged** (isolated by
  `if constexpr`), so GB10's all-padded path keeps its codegen.

A first version stored the scale in the unused `qb8` padding and let the sds loop
read it back. That is a cross-thread dependency without a barrier, and it produced
garbage greedy output (`u32s` identity diff). Writing `sds` in the staging thread
fixes it and avoids an extra barrier.

### 2.2 Raw-panel skip-f32 (`cuda_backend.rs`)

`q80_panel_consumer_ready` previously required a registered `q80_pad48` plane, so
a planeless Q8_0 consumer stayed mode 1 and wrote f32. It now treats a planeless
Q8_0 whole-256 MatMul as panel-ready: the raw-panel fallback is the same wide
schedule and hits the producer's swz cache entry. The strict window
(`fused_a_q80_panel`), runtime gate (`mmq_q80_swz_skip_f32_enabled`) and
dead-write guard are unchanged, so mode 1, legacy prefill, debug/trace readers
and `MINFER_MMQ_Q80_PANEL=0` still fall back to f32. Tests updated:
`q80_skip_map_*` expects the raw consumer panel-ready; attention
`no_panel_raw` now skips, and a new `panel_off` case keeps the fallback.

Formal skip-only A/B (before the u32 loader, `MINFER_Q80_RAW_SKIP_F32=1`):
A2000 7B Q8_0 pp512 1,420.49 → 1,446.46 = **1.0183×** (pre-registered ≥1.008
pass), candidate/llama 0.8932×; controls 1.0021/1.0014/1.0014×; identity
identical.

## 3. A2000 A/B (target met)

`nuc11btmi7`, A2000 12 GB, CUDA 12.8.93; `scripts/bench_cells/1121-a2000.toml`,
3 strict alternating rounds, f16 KV, `n_ctx=4096`; baseline `6a2da6c`
(`/tmp/1070-rawpanel-v3`), candidate this branch (`/tmp/1121-final-bin`), llama
`ca3d5a3e1` (build commit verified; same binary as record 207).

| cell | arm | rounds (tok/s) | median | ratio |
|---|---|---:|---:|---:|
| 7B Q8_0 pp512 | llama | 1,664.14, 1,633.02, 1,633.70 | 1,633.70 | 1.0000× |
| | baseline | 1,447.49, 1,430.20, 1,424.89 | 1,430.20 | 0.8754× llama |
| | candidate | 1,586.02, 1,583.75, 1,561.93 | **1,583.75** | **0.9694× llama; 1.1074× baseline** |
| 7B Q4_K_M pp512 | baseline → candidate | 1,451.41 → 1,450.40 | | **0.9993×** |
| 7B Q5_K_M pp512 | baseline → candidate | 1,331.46 → 1,331.68 | | **1.0002×** |
| 0.6B Q8_0 pp2048 | baseline → candidate | 13,932.00 → 13,948.04 | | **1.0012×** |

Bars: candidate/baseline ≥ 1.03 **pass** (1.1074×), candidate/llama ≥ 0.95
**pass** (0.9694×); all controls ≥ 0.99 pass; `bar_misses=0`,
`command_failures=0`, `provenance_failures=0`, `identity_failures=0`. Greedy
identity (155 prompt / 20 tokens, seed 42): both `a1cacc4a…`.

The candidate is neutral on 0.6B/Q4_K_M/Q5_K_M because the u32 + sds changes are
inside the RAW specialization and the skip-f32 map only adds planeless
consumers.

## 4. GB10 padded regression (isolated)

`dgxspark` GB10, `1116-gb10.toml`, 3 strict alternating rounds; baseline
`/tmp/1116/bin/minfer-cand` (5640815; same all-padded code path as `6a2da6c`),
candidate this branch (sha `6f6358eb…`).

| cell | baseline (tok/s) | candidate (tok/s) | ratio | verdict |
|---|---:|---:|---:|---|
| 7B Q8_0 pp2048 | 4,159.64 | 4,161.53 | **1.0005×** | pass |
| 7B Q8_0 tg128 | 31.43 | 31.29 | 0.9955× | pass |
| 0.6B Q8_0 pp2048 | 28,302.58 | 28,372.21 | 1.0025× | pass |
| 0.6B Q8_0 tg128 | 266.14 | 266.12 | 0.9999× | pass |
| 7B Q4_K_M pp2048 | 4,146.69 | 4,147.58 | 1.0002× | pass |

`bar_misses=0`; identity identical (`a1cacc4a…`).

## 5. Rejected experiments (attribution)

- **Mapping 2** (one 32-bit word per thread, warp reads 4 consecutive chunks):
  A2000 7B pp512 **1,471.20 → 1,156.65 = 0.786×**; 0.6B force-raw 13,208 →
  11,218. The 32-bit shared stores hit a 4-way qb8 bank conflict.
- **Shared-memory raw tile** (coalesced 8B load → `rawbuf` → unpack; KDR=4):
  7B **1,470.20 → 961.76 = 0.654×**; 0.6B force-raw 13,291 → 9,708. The
  +18 KB rawbuf drops A2000 from 2 to 1 block/SM and adds a barrier.
- **`MINFER_MMQ_KD=8` (KDR=8):** 1,280.43 tok/s vs ~1,413–1,450 at KDR=4.
- The runtime `wpad != nullptr` branch from #1070 was already rejected on GB10
  (0.9724×) and is replaced by the RAW specialization; it is kept as record 207.

## 6. Correctness, tests, mutation

- A2000 greedy identity: byte-identical to the map-1 baseline; A2000 targeted
  `cuda_prefill_mmq_parity`: 1 passed, 0 failed, 725 filtered out (12.37 s).
  The parity cases cover the u32 path (even `nb32`), the u16 fallback for
  `id=288`, raw vs padded vs kmajor bit-identity, and 896/288/640 tails.
- Full CUDA suite on GB10 (`scripts/cuda_test.sh`, 2026-12-23): engine lib **700 / 0 / 23**, CLI bin 168 / 0 / 35, integration 46 / 0 / 6 — **914 / 0 / 64** all targets; `cuda_prefill_mmq_parity` and `cuda_issue162_every_launch_site_names_itself_and_leaves_no_latch` pass. Counts match `scripts/test-baselines.toml` (existing tests extended, no new test function).
- **Mutation evidence**: (1) setting the even-chunk raw scale `dsc = 0` makes A2000 parity fail at `mmq_w80: max diff 19.94942 at 2090 (got -2.5444467, want 17.404974)` (`/tmp/1121-raw-mut-u32.log`). (2) Reverting `q80_panel_consumer_ready` to pad48-only (`true` → `false`) fails the skip tests (`the raw-panel fallback is skip-write ready` and `no_panel_raw: raw-panel fallback makes the attention consumer panel-ready`; `/tmp/1121-raw-mut-skip-map.log`). Both were reverted and the restored skip tests pass.

## 7. Scope, limits, follow-ups, artifacts

- The A2000 7B Q8_0 prefill is now **0.9694× llama** (from 0.8696×; target
  ≥0.95 met). The remaining ~3 % is the panel schedule / activation format
  (record 157/159), not admission; no new plane or memory. A2000
  weights+planes stay 8,847.96 MiB (record 206 §5.1); no peak re-sample.
- No new env, config, format or default plane; `MINFER_MMQ_Q80_PANEL=0` opts
  out; `MINFER_MMQ_Q80_PAD48=0` keeps the pre-existing kmajor/native path.
  Turing (`#1117`) and the map-release/shape cleanup (`#1118`) are unchanged.
- **Artifacts**: `/tmp/bench-1121-final` (A2000 bar/controls/identity),
  `/tmp/bench-1121-skip` (skip-only A/B), `/tmp/bench-1121-gb10` (GB10
  regression), `/tmp/1121-a2000-parity.log`, `/tmp/1121-suite-gb10.log`,
  `/tmp/1121-*` (builds, exploratory, mutations).

<- [207 · #1070 raw-panel fallback](./207-a2000-q80-raw-panel.md) · [Index](./index.md) ·
[#1121](https://github.com/yusiwen/minfer/issues/1121)
