# 200 · #1087 — mixed legacy+Q8_0 attention-norm producer fusion (LANDED, bar MISSED)

> **Result**: the mixed `attn_norm` producer group in Qwen2.5-0.5B HF
> `q4_k_m`/`q5_k_m` (12 layers: q/k legacy q5_0/q5_1, `attn_v` Q8_0) now fuses
> into a mode-1 RMSNorm producer that writes f32 + the padded `pad40_t` plane;
> q/k hit the `MmqCache` and v keeps its existing Q8_0 panel path. Over two
> passes `quantize_q8_0_pad40_t` drops **24 → 0**, `rms_norm_f32` **24 → 0**,
> `rms_norm_quant_f32_t` 70 → 94, `quantize_q8_0_a_swz` stays 24,
> `fa_prefill_kv` stays 48, and total launches fall **1212 → 1188 / 1210 →
> 1186**. Wall gain is only **0–0.35 %**: GB10 Q4_K_M 1.0001×, Q5_K_M
> 1.0114×; A2000 Q4_K_M 1.0001×, Q5_K_M 1.0035×. The fused producer's added
> cost nearly equals the removed `rms_norm_f32` + prepass pair (nsys), so the
> pre-registered ≥1.010 mixed-cell bar is **MISSED** on A2000. Accepted with
> the miss recorded on 2026-12-21 after the owner reviewed the report; the
> dual-plane follow-up is [#1090](https://github.com/yusiwen/minfer/issues/1090).
>
> **Bar**: registered in issue [#1087](https://github.com/yusiwen/minfer/issues/1087)
> (created 2026-12-21) before the candidate runs: 5 strict alternating
> `pp2048` rounds on both boxes, candidate/baseline ≥1.0 % on **at least one**
> mixed cell per box, no regression on Q4_0/Q5_0/Q5_1 and whole-256 controls
> (`>= 0.995`). **MISSED**: GB10 Q5_K_M 1.0114× is the only mixed cell at
> `>= 1.010`; Q4_K_M is 1.0001× on both boxes and A2000 Q5_K_M is 1.0035×.
> The per-cell `--strict-bars` floor is 0.995, so `bar_misses = 0`; the
> `>= 1.010` condition was checked separately from the summary ratios.
>
> **Commit**: `e7d4321` (implementation). **Date**: 2026-12-21. **Boxes**:
> `nuc11btmi7` (RTX A2000 12 GB, CUDA 12.8.93) and `dgxspark` (DGX Spark
> GB10, CUDA 13.0). **Fixtures**: `scripts/bench_cells/1087-a2000.toml`,
> `1087-gb10.toml`. Both binaries were built with the pinned Rust 1.97.1.

## 1. Background — where things stood

[#1084](https://github.com/yusiwen/minfer/issues/1084) (record
[199](./199-pad40-attn-output-tail-fusion.md)) fused the attention-output
`pad40_t` prepass for the 0.5B hidden-896 width. Pure-legacy 0.5B models then
drop `quantize_q8_0_pad40_t` from 48 to 0. The official Hugging Face (HF)
Q4_K_M/Q5_K_M files stop at **72 → 24**, because 12 of their 24 layers carry
`attn_v` in Q8_0 while q/k and `attn_output` are q5_0/q5_1. The remaining 24
launches are one q/k prepass per mixed layer per pass (12 per pass, 24 over two
passes), caused by
the mixed `attn_norm` consumer group `[q(legacy), k(legacy), v(Q8_0)]`:

- `fused_a_transposed` only admitted all-K-quant (`fused_a_is_transposed_only`)
  or all-legacy (`legacy_raw_group_ready`) groups;
- `fused_a_q80` only admitted all-Q8_0 groups;
- so the mixed group fell back to `rms_norm_f32` + a standalone
  `quantize_q8_0_pad40_t` before q/k, plus the existing standalone
  `quantize_q8_0_a_swz` for v.

#1087 asked either to fuse or remove that q/k prepass without changing the Q8_0
v path, or to split the producers. The proposed bar was ≥1.0 % on at least one
mixed cell per box, with no regression on the legacy and whole-256 controls.

## 2. Principle — one mode-1 producer, two planes

The mixed group has two possible planes: the transposed `pad40_t` plane for
the legacy raw-NB consumers, and the Q8_0 panel's pre-swizzled plane for v.
#1087 keeps the Q8_0 v path exactly as it was, and asks the producer only to
write the existing mode-1 outputs: f32 (which v keeps reading) plus the
padded `pad40_t` plane (which q/k read). The existing `rms_norm_quant` /
`swiglu_quant` kernels already do this for `d = 896` since #1074, so no CUDA
kernel or SASS change is needed.

The `MmqCache` is a single-entry consecutive-window cache. The producer
records the transposed entry, and q and k both hit it. v then calls
`quantize_q8_0_a_swz`, which overwrites the entry with its swz/native plane.
The mixed consumer window must therefore put **every legacy consumer before
every Q8_0 consumer**. A legacy consumer after v would miss the transposed
entry and launch a standalone prepass anyway; that is correct, but the
producer's pad40_t write would be wasted. This ordering is a
strictness/performance rule, not a correctness requirement: mode 1 always
writes f32, so all fallbacks and the Q8_0 native/panel paths still read valid
data.

Mode 2 is impossible for this group: the Q8_0 v consumer reads f32, so the
f32 output cannot be skipped. The skip map already rejects Q8_0 consumers
via `kquant_skip_consumer_ready`, and `kquant_producer_mode` therefore
degrades a global mode-2 request to mode 1. The new window is mode-1 only.

## 3. Implementation

### 3.1 Design choices

- **Graph-only change.** No CUDA kernel, host wrapper, launch site, SASS,
  environment default, quantization format or weight-registration gate
  changed.
- **Strict mixed window** (`legacy_mixed_window_ready` in
  [`cuda_backend.rs`](../../src/graph/cuda_backend.rs#L586-L628)):
  - `legacy_raw_gates_on()` must hold;
  - `direct_matmul_consumer_window` must be non-empty: every direct consumer
    is a CUDA non-transposed MatMul in the immediately following contiguous
    window, with a registered weight and `in_dim == dim`;
  - consumer types are legacy raw-NB (`Q4_0/Q4_1/Q5_0/Q5_1`, also passing
    `legacy_raw_consumer_ready`) or `Q8_0`, with at least one of each;
  - all legacy consumers precede all Q8_0 consumers;
  - `dim % 32 == 0` (the existing legacy tail gate).
- **Map placement.** A matching producer is added to `fused_a_transposed`
  (`fused_a_ok`), not to `fused_a_kquant_skip` and not to `fused_a_q80`.
  Pure legacy and pure Q8_0 groups keep their existing maps.
- **Producer kinds.** The window is evaluated for the same producers as the
  existing mode-1 legacy map: `RmsNorm` and `SwiGLU`. The 0.5B cells exercise
  only `attn_norm`; SwiGLU has map and execution coverage.
- **Rejected alternatives.** Splitting q/k and v into duplicate producers
  would add a second norm pass and require model-graph changes. Relaxing
  `legacy_raw_group_ready` to ignore Q8_0 consumers would admit Q8_0-first,
  wrong-width or non-contiguous groups and waste the producer's plane. A
  dual-plane producer (also writing the Q8_0 swz plane and possibly skipping
  f32) was deferred to [#1090](https://github.com/yusiwen/minfer/issues/1090).
- **Boundary.** Non-256 Q8_0 attention output (`Q8OUT`) and non-256 Q8_0
  producer fusion remain whole-256-only; no 0.5B Q8_0 cell is added here.
  The f6 `qwen2.5-0.5b-q8_0` reference would also expose those Q8_0
  producer gaps, so the boundary is explicit rather than silently untested.

### 3.2 Key code

The new predicate
([`cuda_backend.rs`](../../src/graph/cuda_backend.rs#L586-L628)):

```rust
fn legacy_mixed_window_ready(&self, graph: &crate::graph::ComputeGraph, id: NodeId) -> bool {
    if !Self::legacy_raw_gates_on() {
        return false;
    }
    let dim = graph.node(id).out_shape[0];
    if dim == 0 || dim % 32 != 0 {
        return false;
    }
    let Some(consumers) = graph.direct_matmul_consumer_window(id) else {
        return false;
    };
    let mut saw_legacy = false;
    let mut saw_q80 = false;
    for &cid in &consumers {
        let cn = graph.node(cid);
        if cn.backend != Some(BackendTag::CUDA) {
            return false;
        }
        if !matches!(&cn.op, Op::MatMul { transpose_b: false }) {
            return false;
        }
        let NodeMeta::MatMul(m) = &cn.meta else {
            return false;
        };
        if m.in_dim != dim || self.state.get_weight_ptr(&m.weight_name).is_none() {
            return false;
        }
        match m.weight_ttype {
            TensorType::Q4_0 | TensorType::Q4_1
            | TensorType::Q5_0 | TensorType::Q5_1 => {
                if saw_q80 || !self.legacy_raw_consumer_ready(graph, cid) {
                    return false;
                }
                saw_legacy = true;
            }
            TensorType::Q8_0 => saw_q80 = true,
            _ => return false,
        }
    }
    saw_legacy && saw_q80
}
```

The map union in `set_fused_a_map`
([`cuda_backend.rs`](../../src/graph/cuda_backend.rs#L281-L299)):

```rust
.filter(|n| {
    graph.fused_a_is_transposed_only(n.id)
        || self.legacy_raw_group_ready(graph, n.id)
        || self.legacy_mixed_window_ready(graph, n.id)
})
```

`mmq_quantize_transposed` gains one test-only liveness note
(`cuda_mmq_a_prepass_transposed`) on its launch path, so the new tests can
prove the standalone prepass was actually elided rather than merely
producing the same numbers.

### 3.3 Pitfalls

- **Compiler pin.** The first candidate was accidentally built with the
  harness's Rust 1.100.1, while the baseline and CI use the repo-pinned
  1.97.1. Pure-legacy controls then read about −0.5 %, and the candidate was
  rebuilt. All numbers in this record compare two 1.97.1 binaries.
- **Per-cell bars vs the issue's "at least one" bar.** `bench_matrix` bars
  are per cell. The fixtures encode the 0.995 no-regression floor; the
  ≥1.010 "at least one mixed cell" condition is checked from the summary
  ratios and reported here. `--strict-bars` alone cannot fail on the
  ≥1.010 miss.
- **The launch win does not equal a wall win.** The producer's added work is
  almost the sum of the two kernels it replaces. The net saving is only
  launch overhead plus one avoided f32 read. The 24 removed launches are
  real, but the wall-clock effect is small: GB10 Q4_K_M and A2000 Q4_K_M
  read 1.0001×, A2000 Q5_K_M 1.0035× and GB10 Q5_K_M 1.0114× (+1.14 %).
  The Result's `0–0.35 %` range is the nsys net kernel saving (0.02–0.35 %),
  not the wall range.
- **Control noise.** Pure-legacy and whole-256 cells do not execute the new
  branch. A same-binary (candidate vs candidate) 5-round control run shows
  the noise floor directly: GB10 ratios 0.9943–1.0016, A2000 0.9983–1.0025,
  all `separation=False`. Several control cells in the main run (0.9959×,
  0.9962×, 0.9967×, 0.9980×) sit inside that floor.

## 4. Verification

- **Tests** — new
  [`mixed_producer.rs`](../../src/graph/cuda_backend/tests/mixed_producer.rs):
  1. map strictness: eligible `[Q5_0/Q5_1, Q5_0/Q5_1, Q8_0]` at 896 and a
     whole-256 512 mixed group. Q8_0-before-legacy / Q8_0-in-the-middle,
     legacy+Q4_K, `in_dim != dim`, CPU/unregistered/transposed Q8_0 or
     legacy, interleaved or extra non-MatMul consumers are all rejected. Pure
     legacy (896 mode 1, 512 skip) and all-Q8_0 maps are unchanged. Mode 0/1/2
     and skip accessor assertions, with a control assertion that the forced
     `NbBtGuard::mode2()` setup really selects mode 2;
  2. execution at `nt = 16` and `nt = 130`: q/k/v outputs and f32 output
     bit-identical to unfused; mode 1 removes the standalone prepass
     (`prepass = 0` vs 1 unfused), q80 panel stays 1; forced mode 2 still
     writes f32 and stays mode 1; panel-off native Q8_0 fallback also
     bit-identical with `prepass = 0`;
  3. SwiGLU mixed producer: map/mode-1/forced-mode-2 execution matches
     unfused bit-for-bit.
- **Mutations** — five, all caught:
  1. remove the mixed map term → `mixed_q50: mixed [legacy, legacy, Q8_0]
     must fuse in mode 1` fails;
  2. allow mixed into the skip map → `mixed_q50: mixed group is never
     skip-eligible` fails;
  3. drop the legacy-before-Q8_0 rule → `SwiGLU Q8_0-before-legacy must be
     rejected` fails;
  4. drop the `in_dim == dim` check → `dim_mismatch: must not enter the
     mixed producer window` fails;
  5. remove the producer's `MmqCache` record → `nt=16: mode 1 must remove
     the standalone pad40_t prepass` reports `left: 1, right: 0`.
  Logs: `/tmp/mut-1087-m{1..5}.log`.
- **Greedy identity** — 155-prompt-token identity, 20 greedy tokens, seed 42,
  arms baseline / candidate / mode1 / unfused: Q4_0 `c2d974c5…`; Q5_0,
  f6 Q5_1, Q4_K_M, Q5_K_M all `581f1aff…` on both boxes (identical to
  #1084).
- **`nsys`** — exact expected counts pass on both boxes; see §5.2.
- **Suites** — GB10: engine lib **698 / 0 / 22**, all targets **912 / 0 /
  63**; A2000: engine lib **700 / 0 / 23**, all targets **914 / 0 / 64**
  (the +3 tests are `mixed_producer.rs`; CLI bin 168/35 and integration
  46/6 unchanged). `cuda_prefill_mmq_parity` is green inside the suites.
- **Regression matrices** — GB10 11-cell **0.9929–1.0040×** (bars 0.98),
  A2000 5-cell **0.9993–1.0015×** (bars 0.99). All pass, `bar_misses = 0`.
  A same-binary self-comparison on the negative control cells gives
  0.9943–1.0016× (GB10) and 0.9983–1.0025× (A2000), all
  `separation=False`.
- **No launch-site/SASS change** — no new `<<<` site; the launch-site
  fixture stays at 180 rows; no CUDA kernel source changed.

## 5. Results

### 5.1 Five strict alternating `pp2048` rounds

**DGX Spark GB10** (`minfer-gb10-baseline` `bde89c34…` → candidate `d7bc3639…`):

| cell | baseline | candidate | ratio | delta | bar |
|---|---:|---:|---:|---:|---|
| 0.5B Q4_0 | 32,241.1 | 32,136.1 | 0.9967× | −0.33 % | ≥0.995 pass |
| 0.5B Q5_0 | 30,284.9 | 30,321.6 | 1.0012× | +0.12 % | ≥0.995 pass |
| 0.5B Q5_1 (f6) | 32,815.2 | 32,832.1 | 1.0005× | +0.05 % | ≥0.995 pass |
| 0.5B Q4_K_M | 30,178.5 | 30,182.4 | **1.0001×** | **+0.01 %** | ≥0.995 pass; ≥1.010 miss |
| 0.5B Q5_K_M | 32,264.2 | 32,631.1 | **1.0114×** | **+1.14 %** | ≥1.010 pass (only one) |
| 0.6B Q4_0 | 28,162.2 | 28,203.4 | 1.0015× | +0.15 % | ≥0.995 pass |
| 0.6B Q5_1 | 26,511.5 | 26,411.3 | 0.9962× | −0.38 % | ≥0.995 pass |
| 0.6B Q5_K_M | 25,230.7 | 25,428.6 | 1.0078× | +0.78 % | ≥0.995 pass |
| 0.6B Q8_0 | 26,937.7 | 26,827.3 | 0.9959× | −0.41 % | ≥0.995 pass |
| 7B Q4_0 | 4,040.3 | 4,035.6 | 0.9988× | −0.12 % | ≥0.995 pass |

**RTX A2000 12 GB** (`minfer-1087-baseline` `ea1288cb…` → candidate `fb63e7c8…`):

| cell | baseline | candidate | ratio | delta | bar |
|---|---:|---:|---:|---:|---|
| 0.5B Q4_0 | 16,529.3 | 16,496.4 | 0.9980× | −0.20 % | ≥0.995 pass |
| 0.5B Q5_0 | 15,367.2 | 15,353.9 | 0.9991× | −0.09 % | ≥0.995 pass |
| 0.5B Q5_1 (f6) | 15,005.1 | 15,029.0 | 1.0016× | +0.16 % | ≥0.995 pass |
| 0.5B Q4_K_M | 15,312.9 | 15,314.9 | **1.0001×** | **+0.01 %** | ≥0.995 pass; ≥1.010 miss |
| 0.5B Q5_K_M | 14,920.9 | 14,972.8 | **1.0035×** | **+0.35 %** | ≥0.995 pass; ≥1.010 miss |
| 0.6B Q4_0 | 12,983.1 | 12,967.2 | 0.9988× | −0.12 % | ≥0.995 pass |
| 0.6B Q5_1 | 11,871.8 | 11,880.1 | 1.0007× | +0.07 % | ≥0.995 pass |
| 0.6B Q5_K_M | 12,074.1 | 12,058.2 | 0.9987× | −0.13 % | ≥0.995 pass |
| 0.6B Q8_0 | 13,664.9 | 13,670.6 | 1.0004× | +0.04 % | ≥0.995 pass |
| 7B Q4_0 | 1,447.1 | 1,447.0 | 0.9999× | −0.01 % | ≥0.995 pass |

**Verdict**: bar **MISSED**. A2000 has no mixed cell ≥1.010. GB10 has one
(Q5_K_M 1.0114×) while Q4_K_M is flat. The owner accepted the result on the
launch-count/risk basis after the report, with the miss recorded here.

### 5.2 `nsys` census and attribution (two passes; both boxes)

| kernel / count | Q4_K_M baseline → candidate | Q5_K_M baseline → candidate |
|---|---:|---:|
| `quantize_q8_0_pad40_t` | 24 → **0** | 24 → **0** |
| `rms_norm_f32` | 24 → **0** | 24 → **0** |
| `rms_norm_quant_f32_t` | 70 → **94** | 70 → **94** |
| `quantize_q8_0_a_swz` (v) | 24 → 24 | 24 → 24 |
| `fa_prefill_kv` | 48 → 48 | 48 → 48 |
| total launches | 1212 → **1188** | 1210 → **1186** |

The same 70 pre-existing fused launches exist in both binaries; the added
24 are the mixed `attn_norm` producers. Kernel-time deltas:

| box / cell | removed `rms_norm_f32` + `pad40_t` | added 24 fused RMSNorm | net kernel saving |
|---|---:|---:|---:|
| GB10 Q4_K_M | 0.871 + 1.287 = 2.16 ms | +1.70 ms | **0.46 ms** (~0.35 %) |
| GB10 Q5_K_M | 0.807 + 1.193 = 2.00 ms | +1.78 ms | **0.22 ms** (~0.16 %) |
| A2000 Q4_K_M | 1.630 + 2.032 = 3.66 ms | +3.62 ms | **0.04 ms** (~0.02 %) |
| A2000 Q5_K_M | 1.643 + 2.096 = 3.74 ms | +3.05 ms | **0.69 ms** (~0.26 %) |

Other kernels drift between sequential profiles: A2000 Q4_K_M raw-NB
129.54 → 136.32 ms, while GB10 Q5_K_M raw-NB 52.45 → 51.88 ms and Q6_K
8.64 → 8.30 ms. That explains why wall gains do not track the net RMS
saving exactly. The wall runs are authoritative for the bar, and the
GB10 Q5_K_M +1.14 % should not be read as a general 1 % gain.

### 5.3 Controls and noise

The control cells do not execute the new branch. Same-binary (candidate vs
candidate) 5-round runs measure the protocol noise directly:

| control cell | main candidate/baseline | same-binary self-ratio |
|---|---:|---:|
| GB10 0.5B Q4_0 | 0.9967× | 0.9973× |
| GB10 0.6B Q5_1 | 0.9962× | 0.9943× |
| GB10 0.6B Q8_0 | 0.9959× | 1.0016× |
| GB10 7B Q4_0 | 0.9988× | 0.9993× |
| A2000 0.5B Q4_0 | 0.9980× | 0.9983× |
| A2000 0.5B Q5_0 | 0.9991× | 1.0003× |
| A2000 0.6B Q4_0 | 0.9988× | 1.0025× |
| A2000 0.6B Q5_K_M | 0.9987× | 0.9993× |
| A2000 7B Q4_0 | 0.9999× | 1.0000× |

All self-comparisons and all main bars are `separation=False`. The
regression matrices (GB10 0.9929–1.0040×, A2000 0.9993–1.0015×) pass their
0.98/0.99 bars with `bar_misses = 0`.

## 6. Lessons

1. **A launch-count win can be a memory-traffic wash.** Fusing a producer
   with a prepass pays only if the producer's extra writes stay cheaper than
   the removed kernel. Here the fused RMSNorm's added cost all but equaled
   `rms_norm_f32` + `quantize_q8_0_pad40_t`. Check kernel-time deltas before
   betting a wall-clock bar on launch count.
2. **A mixed consumer group needs an order rule, not just a type rule.**
   With a single-entry consecutive cache, all legacy consumers must run
   before the Q8_0 consumer that overwrites the entry. Otherwise the
   producer's plane is wasted even though the result is still correct.
3. **Pin the compiler on both sides.** A 0.5 % pure-legacy delta came purely
   from comparing a Rust 1.100.1 candidate against a 1.97.1 baseline. Always
   check the control cells before reading a mixed-cell result.
4. **Measure the noise floor with a same-binary arm.** A same-binary
   5-round control run (down to 0.9943× on GB10) is the fastest way to
   distinguish a control regression from protocol noise.
5. **Per-cell bars cannot express "at least one cell".** A pre-registered
   any-of bar must be checked from the summary (or encoded in the harness),
   not inferred from `bar_misses = 0`.

## 7. Hand-off

> **#1090 follow-up update (2026-12-21)**: the dual-plane trial (record
> [201](./201-dual-plane-mixed-attn-norm-producer.md)) removed the remaining `q8_a_swz` launches
> (24 → 0) and skipped f32, but the clean A2000 wall gain stayed at
> +0.84 % / +0.55 % — below the ≥1.010 mixed-cell bar. Measured no-go;
> candidate not merged.

- **#1090** — trial a dual-plane mixed producer: write the Q8_0 swz panel
  beside `pad40_t` and, if safe, skip f32. This could remove the remaining
  24 `quantize_q8_0_a_swz` launches (0.44–0.98 ms over two passes) and the
  f32 write, at the cost of a new kernel and `MmqCache` dual-entry. Expected
  extra gain is roughly +0.4–0.7 %. It may still miss the 1.0 % bar.
- **Boundary** — non-256 Q8_0 attention output (`Q8OUT`) and non-256 Q8_0
  producer fusion remain whole-256-only; no 0.5B Q8_0 cell is added here.
- No environment default, quantization format, weight-registration gate,
  `kquant_skip_consumer_ready` or `Q8OUT` decision changed.

**Artifacts**: GB10 `/tmp/bench-1087-gb10/`, `/tmp/noise-1087-gb10/`,
`/tmp/reg-1087-gb10/`, `/tmp/1087-bin/minfer-gb10-{baseline,candidate}`;
A2000 `nuc11:~/nuc11-1087/bench-1087-a2000/`,
`~/nuc11-1087/noise-1087-a2000/`, `~/nuc11-1087/reg-1087-a2000/`,
`~/nuc11-1087/bin/minfer-1087-{baseline,candidate}`, local
`/tmp/a2000-1087/summary.{json,md}`; mutation logs
`/tmp/mut-1087-m{1..5}.log`.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md) · [#1090](https://github.com/yusiwen/minfer/issues/1090)
