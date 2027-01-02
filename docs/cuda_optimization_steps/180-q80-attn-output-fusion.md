# 180 · #1005 — the q8_0 attention-output prepass fuses into the FA prefill: pp2048 **+1.7 %**, prepass launches **0**

> **Result**: the q8_0 prefill's last standalone `quantize_q8_0_a_swz` prepass — the attention output —
> is gone. `fa_prefill_kv`'s new `Q8OUT` epilogue writes record 174's `qa8`/`sda` plane in the same
> kernel from a bank-padded f32 stage in the freed K/V shared memory; the host records the plane in
> the `MmqCache` so the following q8_0 panel GEMM hits it. Causal f16 KV and causal packed q8_0 KV
> (per-tile directly, or after the once-per-layer f16 staged route) use it; windowed and f32 KV keep
> the ordinary path. Same-session alternating `pp2048` on Qwen3-0.6B Q8_0: **24 970 → 25 390 tok/s =
> 1.0168× (+1.68 %)** (8 rounds, final binary); an earlier 8-round block on the pre-direct-packed
> build read **25 109 → 25 458 (+1.39 %)**. The record-179 binary itself read 24 970 in the final
> session, so the box was slower than its 25 561 session. Over two prefill passes
> `quantize_q8_0_a_swz` fell **56 → 0**; the fused attention kernel reads 383.2 µs against the
> 367.3 µs attention plus 52.0 µs prepass it replaces. The epilogue's own +15.9 µs is less than the
> prepass it removes. The skip-f32 write landed in [record 181](./181-q80-skip-f32.md).
> **Bar**: [#1005](https://github.com/yusiwen/minfer/issues/1005) (opened 2026-12-16): bit-identical
> (`cuda_prefill_mmq_parity` + the 134-token/40-token greedy check), full CUDA lib suite green;
> `pp2048` ≥ +1 % over the record-179 binary on the same box/session, with the `attn_o` prepass
> launches gone; `pp512` / `pp1024` / 7B Q8_0 not regressing; K-quant and decode unchanged; the
> attention kernel's own latency reported; the fused shared-memory/register inputs reported and
> non-fused FA launches keeping their original shared-memory size. **MET** — the final 8-round
> same-session `pp2048` is **+1.68 %** (25 390 vs 24 970 tok/s);
> engine lib `671 passed / 0 failed / 22 ignored` (`885 passed / 0 failed / 63 ignored` in all test targets), cross-cells §3.4,
> latency §3.2, resources §3.6.
> **Commit**: `40d3038`. **Date**: 2026-12-17. **Box**: `dgxspark`, default configuration, idle.

## 1. Background — where things stood

Record [179](./179-q80-a-fuse-producers.md) fused the q8_0 activation prepass into RMSNorm and SwiGLU
and closed [#1002](https://github.com/yusiwen/minfer/issues/1002). The attention output was the one
remaining prefill producer whose activation still crossed a standalone `quantize_q8_0_a_swz` launch:
28 launches per pass on Qwen3-0.6B Q8_0, 2.96 ms over two passes in this record's free-clock nsys
census (record 178's clock-locked ncu sum was 3.78 ms per pass). The prefill
`fa_prefill_kv<CAUSAL, KV_LAYOUT_F16, 128>` (and the hd-64 and packed instantiations) writes its
wmma accumulator tile directly to `o[(tq0 + row) * nh * hd + h * hd + ...]`; the raw tile is the
`attn_o` input at `id = nh * hd`. Record 174 fixed the exact plane layout and quantizer, and record 179
fixed the `MmqCache` window and the host wiring that makes the following panel GEMM skip its
prepass. #1005 is the last producer in that sequence.

The issue's resource warning was specific. Record [119](./119-c4-fa-tile-128.md) removed the old
tail-tile f32 output stage when the query tile doubled to 128 rows: at hd 128 the 64 KB stage was
the whole shared-memory budget, and the launcher had to take `max(existing smem, output tile)` (the
#865 story; records [51](./51-r48-fap2-register-softmax.md) and
[53](./53-r50-fa-tkv-16.md)). The all-tile stage in this change therefore had to fit with the
existing f16 double-buffered K/V tiles, or the hd-128 opt-in had to be raised for the q8_0 direct
case, and the non-fused instantiations had to stay inert. The other candidate was the
direct-fragment four-lane quantizer; that alternative was not needed once the staged route was
measured.

## 2. Design and implementation

### 2.1 The fused epilogue

`fa_prefill_kv` has a trailing `Q8OUT = false` template parameter. The non-fused instantiations are
byte-for-byte the same code path. Only four causal fused instantiations exist: f16 KV and packed
q8_0 KV at hd 64 and hd 128. The attention producer's effective layout selects the instantiation.

For a full tile the normalized wmma accumulators are still written to global `o`, and the same
fragments are also written to the freed K/V shared-memory region as an f32 stage. For a tail tile
the existing predicated output writes also stage each valid element into the same stage. Padding
rows have no stage write; the quantizer zero-fills their q8 bytes, matching the standalone
prepass.

After the K/V loop a barrier guards the stage. The block's 256 threads walk the head's `HD / 32`
chunks for each of the 128 token rows. A 32-value chunk computes its maximum, scale, and packed q8
bytes with the standalone prepass's exact arithmetic, then writes the payload and the scale at
record 174's swizzled addresses for the `(128-token block, k-tile)` plane. The f32 output remains
(mode 1); removing it landed in [record 181](./181-q80-skip-f32.md).

### 2.2 The bank-padded f32 stage

The stage row stride is `HD + 4` floats, not `HD`. With the packed stride every row starts on the
same shared-memory bank group, and the 32-value chunk reader aliases across rows. The +4-float
padding spreads consecutive rows across the banks. This was not cosmetic: in a 3-arm, 6-round
`pp2048` block the unpadded fusion was +0.34 % over base and the padded build +1.14 % (+0.80 % over
unpadded), while the fused attention median fell from 390.5 µs to 384.5 µs in that block (383.2 µs
in the final profile).

The padded stage is 67 584 B at hd 128 and 34 816 B at hd 64. The f16 dynamic shared-memory sizes
are already 87 040 B and 36 864 B, so the f16 fused instantiations keep the existing size. The q8_0
direct instantiations previously used 52 224 B and 27 648 B; the fused q8_0 instantiations now need
67 584 B and 34 816 B, so the launcher takes the maximum, and the hd-128 opt-in gains the q8_0 fused
kernel. The non-fused f16 and q8_0 instantiations keep their original sizes.

### 2.3 Host and graph wiring

`gqa_attn_kv_prefill_once` now takes an optional q8 output descriptor. The new
`gqa_attn_kv_prefill_q8` always executes the prefill: the fused route when the effective causal
layout is f16 or q8_0, and the ordinary route otherwise. It returns true only when the fused kernel
wrote the plane and the `MmqCache` entry was recorded. A successful fused launch records the plane
under the attention output pointer, the `(o, dim, nt, kdr)` key, and the `(ntb, nktile)` plane
geometry; the next q8_0 MatMul's `mmq_quantize_a_swz` hits it and skips the prepass. A failed plane
allocation or fused launch runs the ordinary prefill and records nothing; the caller does not run
attention twice.

The route selection is:

| effective causal layout | how it gets there | fused? |
|---|---|---|
| f16 | f16 KV directly | yes, f16 Q8OUT |
| q8_0 | per-tile, or staging refused | yes, q8_0 Q8OUT |
| f16 (from packed q8_0) | once-per-layer `dequant_kv_q8_0_f16` staging | yes, f16 Q8OUT |
| windowed (map/span) | ordinary | no, by the prefill-only gate |
| f32 KV | general kernel | no, by the prefill-only gate |

`set_fused_a_map` now includes `Op::Attn` in the q8_0 producer map. The backend's
`q80_fuse_ok` gate (every consumer is a Q8_0 MatMul, MMQ q8_0 policy enabled, `nt > 16`, causal,
and `dim % 256 == 0`) lives inside the prefill-only branch, after decode and the verify band have
returned. The graph routes through `gqa_attn_kv_prefill_q8` only when that gate is true. The
observation counter `cuda_attn_q80_fused` is incremented in the host wrapper.

The Rust/C++ fused launcher has four causal output sites: `f16` and `q8_0` at hd 64 and hd 128.
The launch-site fixture grows from 148 to 150 sites, and the #162 union driver arms all four. The
`fa_optin_hd128` pre-warm path gains `FA_OPTIN_Q8(true, false, KV_LAYOUT_Q8_0)` and the pre-warm
entry gains the two packed fused instantiations.

### 2.4 Why this route and not the alternatives

The direct-fragment four-lane quantizer (record 51's fragment geometry) would avoid the stage and
its barrier but would scatter 2-byte stores into the swizzled plane. The staged route, once
bank-padded, cost less than the removed prepass, so the more invasive register path was not built.
The shared f32 stage keeps the standalone quantizer's exact arithmetic and addresses, which is what
makes the plane byte-identical. The `Q8OUT` compile-time split keeps every non-fused instantiation
free of the extra per-block stage and the extra epilogue code.

## 3. Verification

### 3.1 Primary bar

`bench -p 2048 -n 8 -r 10` on Qwen3-0.6B Q8_0, alternating the record-179 binary
(`73947b8`-era build) and the final binary for 8 rounds:

| build | rounds | base median | fused median | ratio |
|---|---:|---:|---:|---:|
| final | 8 | 24 970.1 | 25 390.1 | **1.0168× (+1.68 %)** |
| pre-direct-packed | 8 | 25 109.1 | 25 457.9 | 1.0139× (+1.39 %) |

The bar is the same-session ratio, not the historical absolute: the same record-179 binary read
25 561 in the record-179 session and 24 970 here. Both alternating blocks clear +1 %, and the final
block's base median was 2.3 % below that historical session.

The launch-count proof: baseline `quantize_q8_0_a_swz` 56 launches / 2.96 ms over the two-prefill-pass
profile; final 0. The final profile's fused attention family is 56 launches of the `Q8OUT=true`
instantiation, with no prepass.

### 3.2 Attention kernel latency and safety

Free-clock nsys per-launch medians in the same `pp2048` profile shape:

| kernel | baseline | fused |
|---|---:|---:|
| `fa_prefill_kv` (Q8OUT=true in fused) | 367.3 µs | 383.2 µs |
| `quantize_q8_0_a_swz` (attention class) | 52.0 µs | — |
| net | — | **−36.0 µs per layer** |

Over the 56 launches of the two-pass profile the attention family rises 21.46 → 21.91 ms while the
prepass family falls 2.96 → 0 ms: a net 2.50 ms / two passes (1.25 ms/pass) in the kernel sum. Those are
totals over the launches, so their per-launch averages differ from the table's medians (21.46 ms / 56 =
383.2 µs and 21.91 ms / 56 = 391.3 µs, against 367.3 and 383.2 µs). The medians give the attention
kernel's own latency rise as **+15.9 µs per launch** against a removed prepass of 52.0 µs — a net saving of
≈36 µs per layer (≈2.02 ms over 56 launches), where the totals imply ≈44.6 µs per layer. The safety clause
(revert if the epilogue costs more than the removed prepass) does not trigger.

### 3.3 Launch census

All profiles are `bench -p N -n 0 -r 1` with two prefill passes (`warm-up + measured`):

| profile | KV layout | route | `quantize_q8_0_a_swz` | fused attention launches |
|---|---|---|---:|---:|
| baseline, default | f16 | ordinary | 56 | 0 (ordinary `fa_prefill_kv`) |
| final, default | f16 | direct | **0** | 56 f16 Q8OUT |
| final, `MINFER_CACHE_TYPE=q8_0`, N=2048 | q8_0 | staged f16 | **0** | 56 f16 Q8OUT |
| final, `MINFER_CACHE_TYPE=q8_0`, N=64 | q8_0 | direct per-tile | **0** | 56 q8_0 Q8OUT |

The default final profile has no `quantize_q8_0_a_swz` launches and 56 Q8OUT f16 attention
launches. The packed-N=64 profile is the direct q8_0 fused
instantiation, which proves the packed direct route and not merely the f16 staging path.

### 3.4 Cross-cells

| cell | final session | pooled blocks |
|---|---:|---:|
| 0.6B Q8_0 `pp512` | 23 764 → 23 736 (−0.12 %, 4 rounds) | 23 602 → 23 778 (+0.75 %, 8) |
| 0.6B Q8_0 `pp1024` | 25 595 → 25 727 (+0.52 %, 4) | 25 604 → 25 943 (+1.32 %, 8) |
| 0.6B Q8_0 `tg8` | 189.21 → 187.89 (−0.70 %, 5) | 188.705 → 187.85 (−0.45 %, 10) |
| 7B Q8_0 `pp512` | 3 471.07 → 3 475.69 (+0.13 %, 8) | 3 473.52 → 3 477.23 (+0.11 %, 16) |
| 7B Q4_K_M `pp512` | 4 077.10 → 4 062.87 (−0.35 %, 4) | 4 076.29 → 4 064.64 (−0.29 %, 7) |

The default f16 path is identical in the two builds. The earlier block used the pre-direct-packed
build. The final-session cells are within run-to-run noise of the base. The pooled column follows
record 179's extension practice where the final-session block was small (4-5 rounds); it pools the
same alternating rounds from both sessions. The primary bar is the final-session `pp2048` result
above. The unchanged K-quant and decode paths read −0.29 % / −0.45 % pooled (−0.35 % / −0.70 % in
the final session), inside the run-to-run noise band, and their greedy/KV outputs are identical. No
cross-cell shows a reproducible regression.

### 3.5 Correctness

- **Kernel parity** (`q80_swz_attention_fused_kernel_matches_standalone`): hd 64/128, KDR 4/8,
  `n = 200` (one full 128-token block plus a partial tail), nh 4 / nk 2; fused f32 output is
  bit-identical to the ordinary attention output and the `qa8`/`sda` planes are byte-identical to
  the standalone prepass. The tests zero both `sda` planes first because the layout leaves padding
  words outside the written schema. The byte-for-byte plane arm uses the f16 KV fixture; the direct
  q8_0 route uses the same epilogue and is covered by the graph-route and greedy gates.
- **Host cache** (`q80_swz_attention_host_records_the_panel_cache`): the fused wrapper reports
  success, records the expected key, and a sentinel overwrite survives `mmq_quantize_a_swz` (the
  prepass did not launch).
- **Graph routes** (`cuda_q80_attention_output_fuses_into_the_prefill`,
  `..._with_packed_kv`, `..._with_packed_kv_per_tile`): the backend map selects `Op::Attn`, the q8
  consumer group routes to the fused epilogue, and the f16, packed-staged and packed-per-tile
  counters move (the per-tile route leaves the staging counter at zero).
- **Parity and greedy**: `cuda_prefill_mmq_parity` is green. The 134-token/40-token greedy check is
  identical to the baseline binary (only timing lines differ) for default f16 and for
  `MINFER_CACHE_TYPE=q8_0`; the 49-token direct-packed case is identical too.
- **Suite**: engine lib `671 passed / 0 failed / 22 ignored`; all targets `885 passed / 0 failed / 63 ignored` in the CUDA run.
  `scripts/check_cuda_launch_returns.py --check-fixture` is green at 150 sites. The source-layout
  and no-CUDA compile gates are listed in §4.
- **Observation gate**: removing `Op::Attn` from the `set_fused_a_map` producer filter makes
  `cuda_q80_attention_output_fuses_into_the_prefill` fail at the `set_fused_a_map must carry the
  attention node` assertion; restoring the line returns all three route tests to green. The host
  cache test separately proves the prepass skip with the sentinel.

### 3.6 Resources (shared-memory and register inputs)

The per-instantiation inputs, with no local or stack spills in any fused kernel:

| layout | hd | base dynamic smem | padded stage | fused dynamic smem | fused regs | ordinary regs |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 64 | 36 864 B | 34 816 B | 36 864 B | 82 | 82 |
| f16 | 128 | 87 040 B | 67 584 B | 87 040 B | 122 | 128 |
| q8_0 | 64 | 27 648 B | 34 816 B | 34 816 B | 80 | 80 |
| q8_0 | 128 | 52 224 B | 67 584 B | 67 584 B | 127 | 128 |

All dynamic sizes are `max(existing, padded stage)` for the fused instantiations. The f16 sizes
are unchanged, and the q8_0 non-fused instantiations keep 27 648 B (hd 64) and 52 224 B (hd 128).
The hd-128 opt-in now covers the q8_0 fused instantiation. At 256 threads these register counts
leave the f16/q8_0 fused kernels at the same 2-block (hd 128) / 3-block (hd 64) register ceiling
class as the ordinary kernels. Occupancy itself was not re-measured with ncu; the shared-memory
and register inputs above are the resources the issue asked to report.

### 3.7 What stays on the ordinary path

- Windowed (map/span) attention: the fused epilogue is causal-only by construction, matching the
  gate. F32 KV is not the FA route. Mixed consumer groups and the MMQ q8_0-off policy keep the
  ordinary producer and prepass.
- The f32 output was still written in #1005 (mode 1); skipping it landed in
  [record 181](./181-q80-skip-f32.md). The packed direct route and the staged
  f16 route both keep the output.
- No second GPU was measured; [#1010](https://github.com/yusiwen/minfer/issues/1010) tracks the
  cross-GPU validation of the q8_0 panel work. The kernel is plain CUDA (sm_121 measured here).

## 4. Verification commands

```
# full CUDA suite (serial; the device state is a single process-wide singleton)
scripts/cuda_test.sh

# the two new device-facing invariants in isolation
cargo test --release --features cuda --lib q80_swz_attention -- --test-threads=1
cargo test --release --features cuda --lib cuda_q80_attention_output_fuses -- --test-threads=1

# launch-site / fixture and docs gates
python3 scripts/check_cuda_launch_returns.py --check-fixture tests/fixtures/cuda_launch_sites.tsv
python3 scripts/check_source_layout.py
python3 scripts/check_docs_links.py
python3 scripts/check_doc_line_anchors.py
python3 scripts/check_anchor_drift.py origin/master
python3 scripts/check_doc_pins.py
```

## 5. Lessons

1. **The shared stage needed a bank-conflict fix, not just a size check.** The issue priced the
   stage in bytes. The first measured cost was the packed row stride aliasing the 32 bank groups.
   Padding the row by four floats turned the route from marginal into a clear win. A shared-memory
   layout that is "the same size" can still be the wrong layout.
2. **The compile-time split is the safety mechanism.** `Q8OUT=false` keeps the extra stage and
   epilogue out of every non-fused instantiation, and the launcher's `max(existing, stage)` is
   computed per effective layout. The q8_0 direct route needs more shared memory than its ordinary
   kernel; the warning in the issue was real and is visible in the resource table.
3. **Put the per-shape gate after the decode/verify return.** Adding `Op::Attn` to the producer map
   made the q8_0 policy query a candidate on every attention node. Keeping `nt > 16` and the map
   lookup inside the prefill branch keeps the decode and verify paths free of the gate.
4. **A fused producer is not judged on its kernel alone.** The attention kernel's own latency rose
   15.9 µs per launch, while the removed prepass was 52.0 µs. Reporting both is what makes the safety
   clause truthful.
5. **"Packed" is two routes.** The q8_0 cache's long causal prefill takes the f16 staged plane,
   while short/window-refused prefills take the direct packed kernel. Both are fused; a launch
   census must name which instantiation ran, not just that the prepass is gone.

<- [179 · #1002: the prepass fuses into RMSNorm and SwiGLU](./179-q80-a-fuse-producers.md) · [Index](./index.md) · [181 · #1006: the q8_0 producers skip the f32 output](./181-q80-skip-f32.md) ->
