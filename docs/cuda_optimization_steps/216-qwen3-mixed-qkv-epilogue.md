# 216 · #1109 — Qwen3 mixed-quant decode QKV epilogue (per-head QK-norm + RoPE + KV store in one launch) (LANDED)

> **Result**: Qwen3-0.6B Q4_K_M `tg128` **363.7 tok/s = 0.9918×** same-window llama.cpp (366.7) on
> GB10 and **1.0288×** the post-#1108 baseline (353.5) — clearing the pre-registered **≥0.90× llama**
> bar and moving the row from record 214's 0.844× (the bulk of that move is the #1108 shape table in
> the baseline). The new epilogue cuts the mixed-QKV spine from **196 → 126 launches/token** (−70 vs
> master; **−126 vs `MINFER_NO_FUSE_QKV=1`**) and the full decode census from **633 → 549/token**
> (−84 vs master; **−154 vs no-fuse**; Q8_0 19,142 and prefill 1,300 unchanged). The replaced
> 6-kernel tail group drops from **106.26 → 41.54 µs/token** (−64.7 µs), and the total nsys kernel-time
> sum falls **2.637 → 2.543 ms/token** (−94.8 µs, −3.6 %); logits over prefill + 8 greedy steps and
> all 28 layers' K/V cell bytes are bit-identical (f16 + f32 KV). Controls: Q8_0 0.9994×, prefill
> 0.9986×, 7B 1.0000×, 14B 1.0039×; greedy identity identical; **5/5 bars**. The first A/B window was
> bimodal (candidate/llama 0.9747×, candidate flat vs baseline); the quiet-box rerun (formal) is
> reported in §4.2, the first window is retained as the noise observation.
> **Bar** (pre-registered 2026-12-27 in `scripts/bench_cells/1109-gb10.toml`, before candidate
> measurement; issue #1109): Qwen3-0.6B Q4_K_M `tg128` candidate/llama **≥ 0.90**; controls Q8_0 /
> Q4_K_M pp2048 / 7B / 14B candidate/baseline **≥ 0.99**; launch count **≥ 60 fewer/token vs master**
> and **≥ 100 fewer/token vs `MINFER_NO_FUSE_QKV=1`** — **MET, 5/5 bars**, measured deltas −84 and
> −154 launches/token.
> **Commit**: candidate `0048c9f` (BENCHMARK-HARNESS/bench_matrix `73aca2e`; fixture `04c154d`).
> **Base**: post-#1108 master `713ee45` / `b13cac4` (baseline binary `726d21e0…`).
> **Date**: 2026-12-27. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, Rust 1.100.1).
> **Issue**: [#1109](https://github.com/yusiwen/minfer/issues/1109).

## 1. Background — what the Qwen3-0.6B Q4_K_M QKV spine actually runs

Issue #1109 identified the remaining Qwen3-0.6B Q4_K_M decode gap. `Op::FusedQkvNorm` (issue #200)
fuses the QKV spine only when `wq/wk/wv` share one quant type (the loader-registered concat weight
`blk.{i}.attn_qkv`). The ticket read Q4_K_M as `q4_K q/k + q6_K v`: all layers mixed, so all of
them fell to the unfused chain.

**The cached file is half mixed, half homogeneous.** A direct GGUF tensor-table census of
`qwen3-0.6b-q4_k_m.gguf` (28 layers) shows:

| layers | q | k | v | class on master |
|---|---|---|---|---|
| 0,1,2,5,8,11,14,17,20,23,24,25,26,27 (14) | Q4_K | Q4_K | Q6_K | mixed → unfused (9 launches) |
| 3,4,6,7,9,10,12,13,15,16,18,19,21,22 (14) | Q4_K | Q4_K | Q4_K | homogeneous → concat `FusedQkvNorm` (5 launches) |

This is llama.cpp's Q4_K_M `use_more_bits` recipe: layers `< n/8`, `>= 7n/8`, and `(i - n/8) % 3 == 2`
bump `attn_v` to Q6_K. It also reconciles the record-205 nsys observation. Its 16-token prefill makes
56 `rope_f32`/`store_kv_f16` launches, while the two-token decode `attn_rope_store_f32` count is 28
for Q4_K_M (14 already-fused concat layers × 2) vs 56 for Q8_0 (28 × 2).

The existing #200 concat arm pays **5** launches per concat layer, not the 4 its comment counts.
`FusedQkvNorm` clears the `MmqCache` its preceding `attn_norm` `rms_norm_quant_pad40` filled, so the
concat matmul launches a standalone `quantize_q8_0_pad40` first, then two `rms_norm_f32` (`q` and
`k` QK-norm) and the no-bias `attn_rope_store`. The mixed layers are 9 launches each: 3 matmuls (the
first hits the `attn_norm` plane), 2 `qk_norm`, 2 `rope_f32`, and 2 stores (one K, one V).

So the baseline QKV spine is **14×9 + 14×5 = 196 launches/token**. The issue's "9 → 4 at 28 layers"
estimate overstates the lever by 2×: only 14 layers are unfused on master.

The QKV nodes also launch the positions→i32 conversions. Each unfused mixed layer converts `positions`
once for each of its two rope nodes and once for its KV-store node (3); each fused node converts
`positions` and `cells` (2). The **full decode launch census** (every kernel, not just the spine) is
therefore 367 common + 196 spine + 70 QKV conversions = **633 launches/token** on master, or 21,522
launches over the 34 `nt==1` forwards of a `bench -p 0 -n 16 -r 1` pass.

Other census facts that scope the change: Qwen3-0.6B Q8_0 is 28/28 homogeneous Q8_0, already on the
concat `FusedQkvNorm` path; Qwen3-0.6B Q5_K_M is 14 mixed + 14 homogeneous Q5_K; Q6_K is 28/28
homogeneous Q6_K.

## 2. Principle — the GPU mechanism

**The mixed chain is launch-bound.** On Qwen3-0.6B the per-layer QKV tail work is tiny: Q/K RMSNorm
over 128-element heads, RoPE over 2048 q + 1024 k elements, and f16 stores of 1024 k + 1024 v
elements. The unfused chain spends 5 extra launches per mixed layer on that work (2 `qk_norm`,
2 `rope_f32`, 2 `store_kv_f16` = 6 kernels vs 1 epilogue, plus the 3 matmuls stay), at the ~1.3–1.7 µs
launch/gap cost measured in the D3 campaign. Merging those 6 kernels into one `attn_norm_rope_store`
kernel turns the mixed layer's 9 launches into **4** (3 matmuls + 1 epilogue) and removes four
intermediate kernel boundaries. The concat layers and Q8_0 are deliberately untouched (lead's
mixed-only decision, which keeps the Q8_0 control launch- and byte-identical).

**Corrected launch accounting** (QKV spine, per decode token, GB10 default gates, f16 KV):

| arm | mixed layers (14) | concat layers (14) | total | vs master | vs `MINFER_NO_FUSE_QKV=1` |
|---|---:|---:|---:|---:|---:|
| master baseline | 9 | 5 | **196** | — | −56 |
| candidate (#1109) | **4** | 5 | **126** | **−70** | **−126** |
| `MINFER_NO_FUSE_QKV=1` | 9 | 9 | 252 | +56 | — |

The fused node also converts `positions`/`cells` once (2 conversions); the unfused mixed chain ran
two rope consumers plus one KV-store consumer (3). That saves one more launch per mixed layer, so the
**full census saves 6 launches per mixed layer** (−84/token vs master, −154/token vs
`MINFER_NO_FUSE_QKV=1`):

| arm | common (FFN, attention, producers, quantizes, norms, embed/lm_head) | QKV spine | QKV pos→i32 conversions | full census/token | 34-forward total |
|---|---:|---:|---:|---:|---:|
| master baseline | 367 | 196 | 70 | **633** | 21,522 |
| candidate (#1109) | 367 | **126** | 56 | **549** | 18,666 |
| `MINFER_NO_FUSE_QKV=1` | 367 | 252 | 84 | **703** | 23,902 |

Qwen3 Q8_0 (`563/token`, 19,142 total) and Qwen3 Q4_K_M prefill (`650/pass`, 1,300 total) are
launch-for-launch identical between baseline and candidate.

The 5-launches-per-mixed-layer **spine** saving holds across the `MmqCache`/tier cases. With
`MINFER_NO_FUSE_QKV=1`, the unfused chain pays the standalone quantize that the mixed node's preserved
cache avoids. On A2000, where Q4_K takes the f32 kernel, the concat layer drops its standalone
quantize (baseline 182 → candidate 112, still −70 vs master, −140 vs unfused).

**Why bitwise.** The epilogue is a verbatim transplant of the unfused kernels' math:

- the per-head Q/K norm is the `rms_norm_f32` body, moved into shared `minfer_rms_norm_scale` /
  `minfer_rms_norm_apply` helpers in `common.cuh` and called by both `rms_norm_f32` and the new kernel
  (one warp per head, same float4 lane mapping, same `warp_reduce_sum` tree, same
  `rsqrtf(ss/d + eps)`, same `x * scale * w`);
- the rope is `minfer_rope_pair` (same `minfer_rope_freq`/cosf/sinf/`minfer_rope_rotate` source as
  `rope_f32`); the new kernel processes q/k pairs one lane per pair, same neox pairing;
- the stores are the unfused `store_kv_f32`/`store_kv_f16` addresses and conversions at `cells[0]`
  (C6), with `positions[0]` only for the rope angle; K/V are not written back because the persistent
  regions are their only readers;
- the three matmuls are the unfused chain's three `MatMul` nodes with identical `(od, id, nt, ttype,
  padded)` dispatch arguments, so per-row decode MMVQ results are identical; the `MmqCache` preserve
  rule (below) makes the first matmul hit the same `attn_norm` pad40 plane the unfused chain hit.

The `rms_norm_f32` refactor is expression-for-expression identical; the #200 Q8_0 gate and the full
CUDA suite are green.

**Why not fold the concat class too.** Doing so would take concat layers 5 → 2 launches
(concat matmul + fused epilogue) and add 42 more launches/token to Q4_K_M (112 total). But it would
also change Qwen3 Q8_0 from 5 → 2 launches/layer and lose the clean "Q8_0 untouched" control. Lead
chose mixed-only for #1109; the concat fold is recorded as a follow-up (§6).

## 3. Implementation

### 3.1 Design choices

- **Extend `Op::FusedQkvNorm`, don't add an op.** `FusedQkvNormMeta.qkv_weight`/`weight_ttype` became
  `weights: FusedQkvNormWeights`: either `Concat { weight, weight_ttype }` (the unchanged homogeneous
  path) or `Mixed { q_weight, k_weight, v_weight, q_ttype, k_ttype, v_ttype }` (#1109). The allocator,
  scheduler, optiming, op matrix and graph-reuse identity are untouched; the CUDA backend branches
  inside the existing arm. Metal refuses a mixed node loudly (its arm stays homogeneous-only). JSON
  export keeps `weight` (null for mixed) and adds `mixed_qkv`.
- **Builder gate** (`models/qwen3/graph.rs`): mixed requires `nt == 1 && layer_gpu && fuse_qkv &&
  !kv_is_packed && hd == 128 && device == Cuda && q/k norms present`, the three weights present with
  the expected `[ne, nqt/nkt]` shapes, at least two distinct quant types, and `nkt == nk * hd`. The
  concat gate is unchanged. A packed q8_0 KV graph and Metal keep the unfused chain for mixed layers.
- **`MmqCache` preserve rule scoped to the mixed descriptor.** `execute_node_inner` treats a mixed
  `FusedQkvNorm` like `FusedFFN`/`MatMul` for the A-quantize memoization: the first of its three
  matmuls hits the `attn_norm` pad40 plane (otherwise the fused node would pay a standalone quantize
  the unfused chain did not). The concat arm keeps the pre-#1109 clear, so Q8_0 stays
  launch-for-launch identical.
- **Pre-declare the shared `cells` input before the first mixed layer's pre-norm.** `cells` is an I32
  graph input, so the allocator assigns it to the CPU backend. The builder otherwise creates it lazily
  when `fused_qkv_norm` asks for it, which places a CPU `Input` node between `attn_norm` and the fused
  node. That is a CPU/CUDA split boundary, and the boundary's `retire` clears the `MmqCache`, so the
  first mixed layer paid a standalone `quantize_q8_0_pad40` the unfused chain did not (the full census
  read 550 rather than 549 launches/token). `GraphBuilder::precreate_cells_input` declares it ahead of
  the pre-norm. The call is gated on the mixed arm, so the homogeneous concat graph (Qwen3 Q8_0) keeps
  its exact node order and split layout. The mixed-gate test asserts no `Input` node sits between a
  mixed layer's pre-norm and its `FusedQkvNorm`.
- **One epilogue launch for all three sections.** `attn_norm_rope_store_f32` maps one warp per q head
  and per k head, then one warp per 32 V elements; a fixed 256-thread block makes the grid a pure
  shape function (capture/replay safe) and `positions[0]`/`cells[0]` are device-read. f32 and f16 KV
  only; packed q8_0 is refused in the host wrapper (builder keeps the unfused chain for it).

### 3.2 Key code (candidate `0048c9f`)

`src/graph/ops.rs` — the descriptor that keeps the concat arm byte-for-byte unchanged:

```rust
pub enum FusedQkvNormWeights {
    Concat { weight: String, weight_ttype: TensorType },
    Mixed {
        q_weight: String, k_weight: String, v_weight: String,
        q_ttype: TensorType, k_ttype: TensorType, v_ttype: TensorType,
    },
}
```

`src/models/qwen3/graph.rs` — the mixed gate and the pre-norm `cells` declaration:

```rust
let mixed_qkv_norm_ok = common_qkv_norm_ok
    && !concat_qkv_norm_ok
    && mixed_qkv_epilogue_ok
    && !b.kv_is_packed()
    && hd == 128
    && nkt == nk * hd
    && Self::qkv_mixed_available(&l.wq, &l.wk, &l.wv, ne, nh * hd, nkt);
let fuse_qkv_norm = concat_qkv_norm_ok || mixed_qkv_norm_ok;
if mixed_qkv_norm_ok {
    b.precreate_cells_input(nt); // before the pre-norm, mixed arm only
}
let normed = b.rms_norm(h, l.attn_norm.as_ref(), eps);
```

`src/graph/cuda_backend.rs` — the mixed arm keeps the `MmqCache` entry (concat arm unchanged):

```rust
let mixed_qkv_norm = matches!(
    (&node.op, &node.meta),
    (Op::FusedQkvNorm { .. }, NodeMeta::FusedQkvNorm(m))
        if matches!(&m.weights, FusedQkvNormWeights::Mixed { .. })
);
if !matches!(&node.op, Op::MatMul { .. } | Op::FusedFFN) && !mixed_qkv_norm {
    self.state.clear_mmq_cache();
}
```

and inside the arm: three `matmul_f32_ptr_layout` calls into `q_ptr`, `q_ptr + nqt`, `q_ptr +
nqt + nkt`, then one `self.state.attn_norm_rope_store(q, k, v, qn, kn, k_region, v_region, nqt,
nkt, hd, eps, ..., pos, cells, layout)`.

`src/cuda/kernels/kv_store.cu` — one epilogue kernel (fixed 256-thread block; grid from shapes):

```cpp
__global__ void attn_norm_rope_store_f32(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    float* __restrict__ kv_k, float* __restrict__ kv_v,
    int nqt, int nkt, int hd, float eps, float freq_base, float freq_scale,
    RopeFreqs freqs, const int* positions, const int* cells, int kv_is_f16);
```

with `minfer_rms_norm_scale` / `minfer_rms_norm_apply` (shared with `rms_norm_f32` in
`common.cuh`, so the norm is bitwise), `minfer_rope_pair`, and the `store_kv_f32/f16` store
addresses. The launcher adds the `launch:attn_norm_rope_store` #162 site.

### 3.3 Pitfalls

- **The issue's 28-mixed-layer premise was wrong**: the file is 14 mixed + 14 concat, so the
  incremental launch gain vs master is 70/token, not 140. The ticket's pre-registration was corrected
  before measurement (lead updated the issue/record) to ≥60 fewer/token vs master (≥100 vs
  `MINFER_NO_FUSE_QKV=1`).
- **The concat arm's standalone quantize** (the node clears `MmqCache`) is why the earlier "9 → 4"
  comment undercounts the concat path's real launch count (5). It cancels in the master→candidate
  delta for the untouched concat layers, so reporting both the node-level and the measured counts
  matters.
- **f16 KV cells are tight:** `store_kv_f16` and attention address halves at `cell * nkt + j`, so the
  f16 payload of `n_rows` cells is the first `n_rows * nkt / 2` f32 words of the region, not
  `row_elems`-strided (the region is sized f32-shaped with `row_elems = nkt`, twice the bytes the
  tight f16 rows use). The KV comparison slices must reflect that.
- **In-place q WAR in the epilogue:** the scale reduction reads the whole raw head before any lane
  writes q; `__syncwarp()` after the reduction orders the in-place pair writes (pairs are disjoint
  across lanes).
- **Launch-site fixture:** the new `<<<` site shifts later line numbers in `kv_store.cu`; regenerate
  `tests/fixtures/cuda_launch_sites.tsv` and add the `sites.rs` arm, then the `MINFER_TEST_ISSUE162=1`
  audit sees it. The fixture is 189 sites on the pre-#1108 base (188 + this site) and **190 sites**
  after rebasing on #1108 (which adds `launch:q4_k_q8_mmvq_r8`, 188 → 189; this branch adds
  `launch:attn_norm_rope_store`, 189 → 190).
- **Layer-0 `cells` split:** the extra `quantize_q8_0_pad40` in the first mixed layer was not a kernel
  bug: `cells` was a lazily created CPU input, and the CPU/CUDA split boundary cleared the cache. The
  fix is the pre-declared input (driven by the measured 550 vs the graph model's 549 launches/token),
  not a cache-rule widening: `Op::Input` remains outside the preserve set.

## 4. Verification

### 4.1 Correctness gates (GB10, 2026-12-27)

- `cuda_mixed_qkv_norm_rope_store_epilogue_matches_the_unfused_chain` (new, `cuda_backend/tests/kv.rs`):
  f32 and f16 PASS. The new kernel is bit-identical to unfused `rms_norm_f32`×2 + `rope_f32`×2 +
  `store_kv_f32/f16`×2 at Qwen3-0.6B geometry (16 q / 8 kv / hd 128), with pos=7, row=1 (C6 cells ≠
  positions) and non-unit norm weights.
- `mixed_quant_fused_qkv_norm_matches_unfused_decode_on_cuda` (new, Qwen3 Q4_K_M real model):
  f16 and f32 PASS. Prefill + 8 greedy decode steps give bit-identical logits (max |Δ| = 0.0) and
  argmax, and all 28 layers' written K/V cell payloads are bit-identical. Topology is 14 Mixed + 14
  Concat `FusedQkvNorm`, 0 `QkNorm`/`RoPE`/`KvcacheStore`, matmul 155 → 113 vs master, 197 vs
  `fuse_qkv=false`; launch counts are candidate 126 vs `fuse_qkv=false` 252 (saved 126) vs master-est
  196 (incremental 70); the packed q8_0 graph keeps 14 concat nodes and falls back the 14 mixed.
- Existing #200 `fused_qkv_norm_matches_unfused_decode_on_cuda` (Q8_0, default + q8_0 KV) PASS; Q8_0
  stays all-Concat.
- CPU eligibility test PASS; `MINFER_TEST_ISSUE162=1` launch-site audit (**190 sites**, 190/190 on
  GB10 and A2000) PASS; `check_cuda_launch_returns --check-fixture` PASS; `bench_matrix --selftest`
  PASS (decode-mode nsys cases added).
- **Full CUDA suite** (`scripts/cuda_test.sh --no-fail-fast`, GB10, 2026-12-27): engine lib **713
  passed / 0 failed / 23 ignored**; all targets **927 passed / 0 failed / 64 ignored** (CLI bin
  168/0/35, integration 46/0/6); `EXIT=0`. That is +3 over the post-#1108 base (710/0/23, all
  targets 924/0/64): one platform-neutral CPU eligibility test and two CUDA-gated tests.
- **Real-model gates** (`FEATURES=cuda scripts/real_model_gates.sh`): 0.5B **35 passed / 0 failed /
  0 ignored** (96.75 s) and Qwen3-0.6B Q8_0 **35 passed / 0 failed / 0 ignored** (124.83 s, f16 KV).
- **compute-sanitizer** (`--tool memcheck` on the new epilogue kernel gate): **1 passed, 0 errors**
  (f32+f16; also 0 errors pre-rebase).
- **Cross-GPU nuc11** (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8, Rust 1.97.1, run on the pre-#1137 branch head; source tree identical to `0048c9f` — the rebase brought only #1137 docs and the #1108 fixture-comment update):
  targeted #1109 tests **1/1** kernel epilogue, **1/1** real-model (+A2000-tier 112-launch model
  assertion), **2/2** #200 Q8_0 control, **1/1** CPU eligibility, and issue162 **190/190** — all
  green (no device-gated skips; the A2000 audit did not hit #1129 on this branch).

### 4.2 A/B fixture (`scripts/bench_cells/1109-gb10.toml`, output `/tmp/bench-1109-ab2`)

Protocol: 5 strict alternating rounds × 3 reps, f16 KV, `n_ctx=4096`, default env; medians of the 5
round medians. Baseline = post-#1108 master binary `726d21e0…` (`713ee45`/`b13cac4`); candidate =
`0048c9f` binary `1bd1216c…`; llama.cpp `ca3d5a3e1` (`ba18aeb9…`). Model files evicted from page cache
before the run (free 51 GiB). `--strict-bars` exited 0 with **5/5 bars passing**:

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B Q4_K_M `tg128` | 353.5 | 363.7 | 366.7 | **1.0288×** | **0.9918×** | ≥0.90 vs llama ✅ |
| Qwen3-0.6B Q8_0 `tg128` | 281.1 | 280.9 | — | **0.9994×** | — | ≥0.99 ✅ |
| Qwen3-0.6B Q4_K_M `pp2048` | 29,225.0 | 29,183.2 | — | **0.9986×** | — | ≥0.99 ✅ |
| Qwen2.5-7B Q4_K_M `tg128` | 53.7 | 53.7 | — | **1.0000×** | — | ≥0.99 ✅ |
| Qwen2.5-14B Q4_K_M `tg128` | 25.5 | 25.6 | — | **1.0039×** | — | ≥0.99 ✅ |

**Window hygiene — the first A/B window was bimodal.** The first run (`/tmp/bench-1109-ab`, same
fixture/bars) also passed 5/5 bars (candidate/llama 0.9747×) but its primary cell was bimodal:
candidate rounds `352.9, 364.1, 364.0, 352.1, 351.4`, baseline flat at `354.5`, llama
`354.9–368.7`. A new SSH session (20:45:03) and a Hermes gateway (20:45:12) had started on spark
during that cell; the README window's Qwen3 cells and this quiet-box rerun (`--only
cells,identity,nsys`) are stable (candidate `363.7, 351.9, 363.7, 363.7, 362.4`; baseline `343.8–355.6`;
llama `358.7–368.5`). The rerun is the formal A/B; the first window is kept as the noise observation.
Greedy identity: 134-token prompt, 20 tokens, output SHA-256 `d3636ae6…` identical for baseline and
candidate (prompt token count 134 both). All 7 nsys `expect` assertions pass.

### 4.3 nsys decomposition (`graph_trace = "node"`, `bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`; 34 `nt==1` forwards)

| arm | common | QKV spine | QKV pos→i32 | total/token | 34-forward total | kernel time/fwd |
|---|---:|---:|---:|---:|---:|---:|
| baseline (#1108) | 367 | 196 | 70 | **633** | 21,522 | 2.637 ms |
| candidate (#1109) | 367 | **126** | 56 | **549** | 18,666 | 2.543 ms |
| `MINFER_NO_FUSE_QKV=1` | 367 | 252 | 84 | **703** | 23,902 | 2.708 ms |

Family counts per token (candidate / baseline): `attn_norm_rope_store` 14 / 0, `rope_f32` 0 / 28,
`store_kv_f16` 0 / 28, `rms_norm_f32` 28 / 56, `attn_rope_store` 14 / 14, `quantize_q8_0_pad40`
42 / 42, `f32_bits_to_i32` 84 / 98; q4_K and q6_K matmul counts unchanged (112 + 29/fwd). Qwen3 Q8_0
(19,142) and prefill (1,300) launch counts are identical baseline vs candidate; their kernel-time
controls are flat (Q8_0 3.421 → 3.405 ms/fwd; prefill 72.30 → 71.38 ms/pass).

**Replaced-group kernel time.** The mixed layers' 6-kernel tail group — the 28 `rope_f32` (37.35 µs)
+ 28 `store_kv_f16` (30.85 µs) + mixed half of the 56 `rms_norm_f32` (38.06 µs) = **106.26 µs/token**
— becomes one `attn_norm_rope_store` launch at **41.54 µs/token** (14 × 2.97 µs), a **−64.7 µs/token**
GPU-time saving. The total nsys kernel-time sum falls **2.637 → 2.543 ms/token** (−94.8 µs, −3.6 %);
unchanged kernels are flat (q4_K 1.138 → 1.129 ms, q6_K 0.793 → 0.789 ms, quantize 0.0540 → 0.0541 ms)
and the positions conversion drops 98 → 84 launches (81.4 → 69.9 µs). Against `MINFER_NO_FUSE_QKV=1`,
the candidate's kernel time is 165 µs/token lower.

## 5. README Performance window (record 216)

The README window is the combined **#1108 + #1109** window (record 215 deferred it): one candidate
binary (`0048c9f`, binary `1bd1216c…`) vs llama.cpp `ca3d5a3e1` (`ba18aeb9…`), 3 reps × 5 strict
alternating rounds, f16 KV, `n_ctx=4096`, default env; output `/tmp/bench-readme-1109` plus the
clean-memory rerun `/tmp/bench-readme-1109-rerun`. Ratios: prefill **1.055–1.318×**, decode
**0.951–1.118×**. The clean rerun cells are 14B and 7B Q8_0 (both pp and tg); the other twelve are
first-pass cells. The Qwen3-0.6B cells were stable (Q4_K_M rounds 361.3–363.5 vs llama 366.2–367.8;
no bimodality, unlike §4.2's first A/B window).

| Model | Prefill minfer (median, range) | Prefill llama (median, range) | ratio | Decode minfer (median, range) | Decode llama (median, range) | ratio | Weights+planes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct Q4_K_M | 31,488 (31,317–31,496) | 27,878 (27,837–28,132) | 1.129× | 395 (394–396) | 397 (396–398) | 0.994× | 0.90 GiB |
| Qwen3-0.6B Q8_0 | 28,094 (27,827–28,197) | 22,807 (22,423–22,916) | 1.232× | 280 (280–281) | 291 (290–291) | 0.965× | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 29,227 (29,010–29,361) | 22,176 (22,156–22,404) | 1.318× | 363 (361–363) | 368 (366–368) | 0.987× | 1.00 GiB |
| Qwen2.5-7B-Instruct Q4_K_M | 4,120 (4,084–4,136) | 3,445 (3,439–3,454) | 1.196× | 53.7 (53.6–53.8) | 48.1 (48.0–48.1) | 1.118× | 8.91 GiB |
| Qwen2.5-7B-Instruct Q5_K_M | 3,723 (3,712–3,743) | 3,375 (3,353–3,381) | 1.103× | 39.7 (39.7–39.8) | 41.8 (41.7–41.8) | 0.951× | 8.23 GiB |
| Qwen2.5-7B-Instruct Q4_0 | 4,019 (4,010–4,027) | 3,809 (3,803–3,810) | 1.055× | 57.3 (57.3–57.5) | 55.6 (55.5–55.6) | 1.031× | 5.44 GiB |
| Qwen2.5-7B-Instruct Q8_0 | 4,091 (4,077–4,101) | 3,748 (3,739–3,778) | 1.092× | 30.5 (30.3–30.6) | 31.2 (31.1–31.3) | 0.975× | 24.87 GiB |
| Qwen2.5-14B-Instruct Q4_K_M | 2,039 (2,026–2,047) | 1,706 (1,702–1,711) | 1.195× | 25.6 (25.5–25.6) | 24.4 (24.4–24.4) | 1.047× | 20.37 GiB |

The combined window moves **Qwen3-0.6B Q4_K_M decode from record 214's 0.844× to 0.987×** (362.9 vs
367.5 tok/s) and prefill to 1.318×. The #1108 shape table is the larger part of the move; #1109 adds
the mixed-QKV epilogue on top. Qwen3 Q8_0 decode is 0.965× (record 214 0.962×), Q8_0 prefill
1.232× (record 214 1.239×). 0.5B 0.994× decode; 7B Q4_K_M 1.118× decode / 1.196× prefill; 14B
1.047× / 1.195×. `Weights+planes` is unchanged (no new plane or registration; record 215 and this
record).

**Window hygiene — page-cache pressure (second witness for [#1133](https://github.com/yusiwen/minfer/issues/1133)).**
The first pass evicted the model files before starting (free 50 GiB), but after loading the 0.5B/7B
cells the cache had filled again. The 14B cell's load started with **18,178 MiB free of 124,544**
and skipped four optional planes (`q6k_exp`, `q6k_dsc`, `q4k_dsc`, `q6k_dpl`), reading **1,633 tok/s
(0.962×)** vs the clean 2,039 (1.195×). The 7B Q8_0 cell's load started with **18,400 MiB free** and
skipped two q80 planes (`q80_p32`, `q80_pad48`), reading 3,976 tok/s (1.066×) vs the clean 4,091
(1.092×). The 14B/7B-Q8_0 decode cells also skipped planes and were rerun. After evicting every GGUF
from page cache (`POSIX_FADV_DONTNEED`, free 51 GiB), the four-cell rerun shows **zero skip lines**;
the table above uses those clean rerun cells and the first-pass cells for the other twelve. This
reproduces record 214's #1133 observation (14B low-mem 1,622 vs clean 2,034) on a second window.

**SVG.** `docs/assets/readme-performance.svg` was regenerated from these medians (record-216 footer;
aria label ASCII `x`, visible values `×`; axes unchanged at prefill 0.95–1.35 and decode 0.70–1.15,
which hold the new ranges). Rendered in headless Chromium light + dark at 1120×760 and checked.

## 6. Scope, memory and follow-ups

- No new persistent weight, plane, format or default: the mixed arm uses the three already-registered
  weights; the only new allocation is the existing `FusedQkvNorm` output buffer; no model-load change.
- **Follow-up [#1135](https://github.com/yusiwen/minfer/issues/1135) (not #1109):** folding the
  concat class into `attn_norm_rope_store` + preserving `MmqCache` for `FusedQkvNorm` would take
  concat layers 5 → 2 launches (Q4_K_M another −42/token to 112; Qwen3 Q8_0 5 → 2/layer,
  ~−84/token), bit-identical, but would move the Q8_0 control and was deliberately left out to keep
  #1109's A/B clean. Filed by lead from the #1108 Q8_0 bar amendment; it depends on this record's
  epilogue kernel.
- Lessons: (1) parse the actual GGUF tensor table before trusting a "mixed quant" premise: the
  per-layer `use_more_bits` recipe splits a filename's "Q4_K_M" into homogeneous and mixed layers;
  (2) count the cache-dependent standalone quantize when claiming launch deltas; (3) a launch count
  claimed from a graph helper must name what it excludes, and nsys is the authority.

<- [215 · #1108 small-id MMVQ shape table](./215-small-id-mmvq-shape-table.md) ·
[Index](./index.md) · [#1109](https://github.com/yusiwen/minfer/issues/1109)

