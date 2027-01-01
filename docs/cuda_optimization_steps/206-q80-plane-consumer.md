# 206 · #1116 — Q8_0 optional planes are MatMul- and type-only: GB10 A/B, memory and the A2000/Turing read

> **Result**: `q80_p32` / `q80_pad48` / `q80_kmajor` are no longer built for an
> embedding-only `token_embd.weight` (a separate `output.weight` exists), and the
> Q8_0 plane gate is now type- and consumer-aware. On GB10 Qwen2.5-7B Q8_0 the
> resident weights+planes drop **26,796.87 → 25,464.54 MiB (−1,332.34 MiB)**:
> the 552.23 MiB decode p32 and 779.62 MiB prefill pad48 of `token_embd.weight`,
> plus **499,968 B of bogus F32 `q80_pad48` planes** the old call site built for
> 1-D norms/biases. Qwen3-0.6B Q8_0 (tied: `token_embd` is the lm_head) keeps its
> token planes and drops only the 98,304 B bogus F32 pads; Qwen2.5-7B Q4_K_M is
> unchanged. GB10 3-round A/B: no kernel or consumed plane changed; all five cells
> pass candidate/baseline ≥ 0.99 (7B Q8_0 pp2048 **1.0012×**, tg128 **1.0074×**;
> 0.6B Q8_0 pp2048 **1.0030×**, tg128 **0.9976×**; 7B Q4_K_M pp2048 **1.0022×**),
> `bar_misses=0`, and the 7B Q8_0 greedy output is byte-identical
> (`a1cacc4a…`, 20 tokens, 155-prompt). A2000/Turing: the admission read was first
> derived from the #1038 replay, then **measured on nuc11** (§5.1): A2000
> weights+planes **8,848.44 → 8,847.96 MiB** (only the 499,968 B bogus F32 pads;
> token p32 → output p32, same block set), pp512 **1.0036×**; 2080 Ti first skips
> move `blk.9` → `blk.12` (dead block pad48 still admitted, #1117). **No GEMM
> optimization or kernel changed.**
> **Date**: 2026-12-23. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0,
> driver 580.196.07) and `nuc11btmi7` (x86_64, A2000 12 GB + 2080 Ti 22 GB,
> CUDA 12.8.93; §5.1). **Code**: `67557d2` (base `3efee64`). **Fixture**:
> `scripts/bench_cells/1116-gb10.toml` (`1116-a2000` was run from an ad-hoc
> config on nuc11; §5.1). **Artifacts**: `/tmp/bench-1116`, `/tmp/1116/mem/`,
> `/tmp/1116/bin/`, `/tmp/bench-1116-a2000`, `/tmp/1116-a2000-mem/`. **Issue**:
> [#1116](https://github.com/yusiwen/minfer/issues/1116).

## 1. Why the planes were dead

Every Q8_0 optional plane is looked up only from a MatMul kernel:

| plane | lookup | consumers |
|---|---|---|
| `q80_p32` | `CudaState::q80_p32_planes(wptr)` | Q8_0 decode MMVQ, `nt = 1` and `2..8` (`dispatch.rs` Q8_0 arm) |
| `q80_pad48` | `CudaState::q80_pad48_plane(wptr, od, id)` | Q8_0 prefill panel/wide (`prefill_mmq.rs`) and `q80_panel_consumer_ready` (plain CUDA `Op::MatMul`) |
| `q80_kmajor` | `CudaState::q80_kmajor_plane(wptr)` | Q8_0 generic prefill MMQ when pad48 is absent (`prefill_mmq.rs`) |

The embedding path is separate: `Op::GetRows` → `embed_rows_on_gpu` reads the raw
registered weight, and it never queries any optional plane. On a separate-output model
`token_embd.weight` is only the embedding, while `output.weight` is the lm_head
MatMul. With tied embeddings (`output.weight` absent) `output` is a clone of
`tok_embd`, so `token_embd.weight` *is* the lm_head weight and must keep its planes.
The same predicate (#1031's `q5k_matmul_consumer`) already encoded this for the
Q5_K `W_dsc` plane.

The old call site also had a **type leak**: `register_weight_q80_pad48` /
`register_weight_q80_kmajor` were called for every `Raw` registration and only
checked `id % 32 == 0` plus `data.len() >= od * nb * 34`. An F32 1-D norm/bias has
`shape = [N, 1]` (`od = 1`) and `data.len() = 4N >= 34N/32`, so it passed the guard
and got a bogus 48-byte Q8_0 plane. On Qwen2.5-7B Q8_0 the 141 F32 tensors built
**499,968 B** of such planes; Qwen3-0.6B Q8_0 built **98,304 B**. The same
arithmetic would admit an F16/BF16 2-D weight, which these cells do not contain.
No consumer ever read them; the leak was pure memory.

## 2. Change, tests and mutation

- `CudaWeightReg::Raw` now carries one `q80_planes` flag instead of `q80_p32`; the
  pure `cuda_weight_reg` takes `matmul_consumer` and sets
  `q80_planes = ttype == Q8_0 && matmul_consumer`. `register_cuda_weight` gates the
  p32 pair and the pad48/kmajor choice on that one flag; the config gates are
  unchanged. The raw registration is unchanged.
- The pure test `q80_planes_require_a_matmul_consumer` pins the 7B geometry
  (`[in=3584, out=152064]`): a MatMul consumer admits, embedding-only refuses, the
  shared mapping keeps tied `token_embd`, `output.weight` and block weights, and
  Q4_K / F32 / F16 / BF16 / Q6_K never report Q8_0 planes. The existing F16/BF16
  and Q4_K/Q5_K tests now call the extended decision.
- **Mutation 1** — removing `&& matmul_consumer` from the decision makes the new
  test fail at `!q80(TensorType::Q8_0, false)` (`0 passed; 1 failed`); restored.
- **Mutation 2** — dropping `ttype == TensorType::Q8_0` (leaving
  `q80_planes = matmul_consumer`) makes it fail at `!q80(TensorType::Q4_K, true)`;
  restored.
- GB10 CUDA suite: **700 passed / 0 failed / 23 ignored** engine lib (all targets
  **914 / 0 / 64**: CLI bin 168/35, integration 46/0/6). CPU suite: **737 passed /
  0 failed / 49 ignored** (aarch64; integration 46/0/6). The 700 includes the new
  platform-neutral test. The previous ledger row (698/22) predated #1092's
  platform-neutral test and ignored cost gate (+1 passed / +1 ignored).
- No kernel, layout, launch condition or config default changed. The only new
  runtime behaviour is which planes are registered at load.

## 3. GB10 A/B and memory

Protocol: `scripts/bench_cells/1116-gb10.toml`, same session, 3 strict alternating rounds,
3 reps, f16 key-value (KV), `n_ctx=4096`; prefill = `pp2048` (`-n 0`), decode = `tg128`
(`-p 0 -n 128`). Both binaries: `cargo build --release --features cuda` (CUDA
13.0; local rustc 1.100.1 from the harness `RUSTUP_TOOLCHAIN`, repo pin 1.97.1);
baseline `1150cfa6…`, candidate `d2840635…`. Bars were pre-registered in the
fixture as candidate/baseline **≥ 0.99** on every cell and run with
`--strict-bars`. `command_failures=0`, `provenance_failures=0`,
`identity_failures=0`, `bar_misses=0`, 30 round records.

| cell | arm | rounds (tok/s) | median | range | ratio | bar |
|---|---|---:|---:|---|---:|---|
| 7B Q8_0 pp2048 | baseline | 4,146.5, 4,145.0, 3,995.2 | 4,145.0 | 3,995.2–4,146.5 | 1.0000× | — |
| | candidate | 4,150.0, 4,156.0, 4,079.6 | 4,150.0 | 4,079.6–4,156.0 | **1.0012×** | pass |
| 7B Q8_0 tg128 | baseline | 30.64, 31.07, 31.14 | 31.07 | 30.64–31.14 | 1.0000× | — |
| | candidate | 31.25, 31.30, 31.74 | 31.30 | 31.25–31.74 | **1.0074×** | pass (separated) |
| 0.6B Q8_0 pp2048 (tied control) | baseline | 28,197.4, 28,272.3, 28,362.1 | 28,272.3 | 28,197.4–28,362.1 | 1.0000× | — |
| | candidate | 28,222.9, 28,504.1, 28,357.6 | 28,357.6 | 28,222.9–28,504.1 | **1.0030×** | pass |
| 0.6B Q8_0 tg128 (tied control) | baseline | 265.62, 266.84, 266.85 | 266.8 | 265.6–266.9 | 1.0000× | — |
| | candidate | 265.92, 266.19, 266.77 | 266.2 | 265.9–266.8 | **0.9976×** | pass |
| 7B Q4_K_M pp2048 (K-quant control) | baseline | 4,143.8, 4,125.6, 4,122.1 | 4,125.6 | 4,122.1–4,143.8 | 1.0000× | — |
| | candidate | 4,142.9, 4,134.6, 4,133.2 | 4,134.6 | 4,133.2–4,142.9 | **1.0022×** | pass |

All ratios sit inside the run's noise except 7B Q8_0 tg128, where the ranges are
separated. The direction is a small improvement, not a regression. Greedy
identity (155-token prompt, 20 tokens, `--greedy --seed 42`, f16 KV): both arms
`rc=0`, output SHA-256 `a1cacc4ace9fc64e664ba7d1b13b5fa9ac2002c243b157be25f48134252db7a6`.

Memory is the server's `minfer_memory_weights_bytes` (`memory_report.weights_bytes`)
after one tiny request, as in records 203/204. The same value includes raw weights, fused
concat copies and every optional plane, and excludes KV/pool. GB10 does not expose
peak VRAM via `nvidia-smi`.

| model | arm | weights+planes (MiB) | delta | optional planes (MiB) |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Q8_0 | baseline | 26,796.87 | — | 18,610.68 |
| | candidate | **25,464.54** | **−1,332.34** | 17,278.34 |
| Qwen3-0.6B Q8_0 (tied) | baseline | 1,903.05 | — | — |
| | candidate | **1,902.96** | **−0.09** | — |

The 1,332.34 MiB drop decomposes exactly as **552.23 MiB** (`token_embd` p32) +
**779.62 MiB** (`token_embd` pad48) + **0.48 MiB** (F32 bogus pad48). The 0.6B
drop is exactly the 98,304 B bogus F32 pad set; its token p32 was never eligible
(`id = 1024 < 2048`), and its 222.57 MiB pad48 is retained because it is the
lm_head weight. No optional-plane skip line appeared in any of the four server
logs; all consumed planes were admitted before and after.

**Read:** on GB10 every MatMul's plane set and every kernel selection is identical. The only
changes are 1.3 GiB less dead resident weight, 1.3 GiB less host-to-device (H2D) traffic at
load, and slightly more E4 activation headroom. The measured throughput is neutral.

## 4. Impact on the completed GEMM optimizations

No general matrix-multiply (GEMM) kernel or dispatch condition changed. The table is the audit
of each completed family:

| family | affected? | why |
|---|---|---|
| Q8_0 prefill panel, skip-f32, fused producers (`q80_pad48`, `q80_panel_consumer_ready`) | **no** | all MatMul Q8_0 weights (196 block + `output`) keep pad48; `token_embd` is a `GetRows` node, not a MatMul consumer |
| Q8_0 decode p32 MMVQ | **no on GB10** | block/output p32 unchanged; `token_embd` p32 was never read; A2000 gains output p32 (below) |
| q4_K/q5_K/q6_K `dsc`/`dpl`/`exp` | **no** | type-disjoint; Qwen2.5-7B Q8_0 has 198 Q8_0 + 141 F32 and zero K-quants; the Q5_K `W_dsc` consumer gate (#1031) is untouched |
| legacy raw-NB / mode-2 skip-write | **no** | Q8_0 still clears `nb_bt_only` as before; legacy and Q5_K flag logic unchanged |
| Q6_K padded repack | **no** | Q6_K still takes `CudaWeightReg::Q6kPadded`, not budget-gated and never Q8_0 |
| fused QKV/FFN concat | **no** | concat copies are raw loader registrations; they never had Q8_0 planes and their raw bytes remain in the cap |
| pad40 / FA prefill | **no** | attention maps/gates read no Q8_0 weight plane |

The newly removed F32/F16/BF16 planes were never consumed by any path either. The
type gate is purely a memory correction.

## 5. A2000 and Turing: derived admission, then measured

At the original GB10 session no A2000/2080 Ti card was reached because only the
hostnames `nuc11`/`nuc11btmi7` were tried. The box is reachable at
`192.168.2.45`, and §5.1 records the later measurement. The #1038 budget replay
below (loader order + actual GGUF metadata) was written first and is kept as the
prediction. A2000 load-start free 11,798 MiB, raw 8,186 MiB, reserve 2,949 MiB,
cap 662–663 MiB. 2080 Ti free 21,841 MiB, raw 8,186 MiB, cap 8,194 MiB. The old
`used=552` A2000 line is the first-skip snapshot. The code actually fills to
~661.7 MiB with block planes.

| device | before #1116 | after #1116 | net |
|---|---|---|---|
| A2000 12 GB | `token_embd` p32 552.23 MiB + ~109.5 MiB block planes | `output.weight` p32 552.23 MiB + the same block planes | **0 MiB**; block budget, peak and prefill unchanged; decode/prompt-end lm_head gains p32 |
| 2080 Ti 22 GB | `token_embd` p32+pad48 1,332 MiB + planes to `blk.9` | block p32 (+561.5 MiB) and block pad48 (+771.5 MiB) fill the cap; first skips move to `blk.12` | peak ~unchanged; p32 is useful decode, pad48 is dead because MMQ is off on Turing |

On A2000 `output.weight` is registered before the blocks, so its p32 (same
[3584, 152064] shape as `token_embd`) takes exactly the 552.23 MiB the token p32
freed. The block plane set is identical. **#1116 therefore does not improve the
0.29× Q8_0 prefill on A2000 and does not change its peak VRAM;** it removes dead
weight and gives the lm_head its decode p32. The A2000 plane census stays in
[#1070](https://github.com/yusiwen/minfer/issues/1070). The Turing/non-MMQ dead
pad48 allocation is [#1117](https://github.com/yusiwen/minfer/issues/1117).

### 5.1 Measured on nuc11 (2026-12-23)

`nuc11btmi7` (x86_64, A2000 12 GB + 2080 Ti 22 GB, CUDA 12.8.93); binaries built
from `3efee64` (`169923ff…`) and `5640815` (`c7321639…`) with `cargo build --release
--features cuda` (pinned Rust 1.97.1). Memory is `minfer_memory_weights_bytes`
after one tiny request (f16, `n_ctx=4096`). The A2000 A/B used
`scripts/bench_matrix.py` (3 strict alternating rounds, `--strict-bars`, same
protocol as `1116-gb10`; the `1116-a2000` config was ad hoc, not committed).

**A2000 7B Q8_0:**

| metric | baseline `3efee64` | candidate `5640815` | delta |
|---|---:|---:|---:|
| weights+planes | 9,278,257,408 B = **8,848.44 MiB** | 9,277,757,440 B = **8,847.96 MiB** | **−499,968 B (−0.48 MiB)** |
| raw registered | 8,186.25 MiB | 8,186.25 MiB | 0 |
| optional planes | 662.20 MiB | 661.72 MiB | −0.48 MiB (bogus F32 pads) |
| first `q80_pad48` skip | `token_embd.weight` (used 552/662) | `output.weight` (used 552) | token plane gone; output pad48 skipped |
| first `q80_p32` skip | `output.weight` (used 552) | `blk.0.ffn_gate.weight` (used 623) | output p32 admitted instead |

The Q8_0 plane bytes are identical: 661.72 MiB = output p32 552.23 + the same block
planes; only the 499,968 B bogus F32 `q80_pad48` set disappears. Pool bytes are
unchanged (8.78 MiB). A2000 pp512: baseline 473.84 tok/s (473.21–482.17),
candidate 475.55 (473.79–480.30) = **1.0036×**. The 0.6B Q8_0 pp2048 control is
14,028.3 → 14,093.2 = **1.0046×**. Both pass the pre-registered ≥0.99 bar, with
`bar_misses=0`, `command_failures=0`, `provenance_failures=0`. This confirms the
derived read: A2000 prefill does not move, and #1070 remains open.

**2080 Ti 7B Q8_0:** the first `q80_pad48` / `q80_p32` skips move from
`blk.9.ffn_down` (used 8193/8194) to `blk.12.attn_q` (used 8179) /
`blk.12.attn_output` (used 8188). `weights_bytes` reads 18,129,533,184 B =
**17,289.67 MiB** → 18,068,133,888 B = **17,231.12 MiB** (−58.55 MiB). Turing
resolves `mmq=false`, so the f16 `w16` cache is active and part of `weights_bytes`
(~0.85–0.91 GiB, free-memory dependent); the plane shift is therefore visible in
the skip logs, not as a clean plane delta. The freed cap still goes to useful
block p32 **and dead block pad48**. #1117 is the device gate for the latter.

Artifacts: `/tmp/bench-1116-a2000/` (summary, rounds, logs), `/tmp/1116-a2000-mem/`
(server metrics and skip logs), copied from nuc11.

## 6. Scope, follow-ups, artifacts

- **Not measured**: F16/BF16 models (the type gate removes the same class of bogus
  plane by construction; only F32 1-D cases were observed in these cells), and
  `MINFER_MMQ_Q80_PAD48=0`/`KMAJOR` registration (the three plane calls share the
  one `q80_planes` branch; the default branch is what the A/B and memory checks
  exercise). A2000/2080 Ti were measured on 2026-12-23 (§5.1). `real_model_gates.sh`
  was not separately run.
- **Follow-ups**: [#1070](https://github.com/yusiwen/minfer/issues/1070) (A2000
  7B Q8_0 census and prefill decision), [#1117](https://github.com/yusiwen/minfer/issues/1117)
  (gate `q80_pad48`/`q80_kmajor` on `mmq_active()` for Turing/`MINFER_MMQ=0`),
  [#1118](https://github.com/yusiwen/minfer/issues/1118) (clear `q80_pad48`/
  `q80_kmajor` maps on model release and give `q80_kmajor` a shape check).
- **Tests**: `cargo test --release --features cuda --lib models::weight_reg`
  (8 passed); GB10 `scripts/cuda_test.sh --no-fail-fast` (700/0/23 lib; 914/0/64
  all targets); CPU `cargo test --release` (737/0/49; integration 46/0/6);
  `scripts/bench_matrix.py --selftest` 0 failures.
- **Artifacts**: `/tmp/bench-1116` (`summary.json`/`summary.md`, logs, identity),
  `/tmp/1116/mem/` (server metrics/logs), `/tmp/1116/bin/` (both binaries),
  `/tmp/bench-1116-a2000` and `/tmp/1116-a2000-mem` (nuc11 measurements).

<- [205 · #1107 decode gate probe](./205-decode-gate-probe.md) · [Index](./index.md) ·
[#1116](https://github.com/yusiwen/minfer/issues/1116)
