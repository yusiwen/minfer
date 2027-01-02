# Support Matrix

Supported quantization formats and model architectures. This page expands the two support sections that used to sit in the README.

## Supported Quantization Formats

minfer supports GGUF v3 files with the following quantized weight types. The CPU backend quantizes activations on the fly: Q8_0 for the simple weight types, and **Q8_K** (llama.cpp's format with precomputed per-subblock sums) for Q4_K/Q5_K/Q6_K. The GPU backends read f32 activations directly for their non-MMQ kernels, matching llama.cpp's Metal backend.

### Supported

| Type | Bits | Block | CPU | AVX2 | CUDA GPU | Metal GPU |
|------|------|-------|:---:|:----:|:--------:|:---------:|
| **Q4_0** | 4 | 18 B / 32 val | ✅ | ✅ | ✅ | ✅ |
| **Q4_1** | 4 | 20 B / 32 val | ✅ | ❌ | ✅ | ✅¹ |
| **Q4_K** | 4 | 144 B / 256 val | ✅ | ✅⁹ | ✅ | ✅¹ |
| **Q5_0** | 5 | 22 B / 32 val | ✅ | ❌ | ✅ | ✅¹ |
| **Q5_1** | 5 | 24 B / 32 val | ✅ | ❌ | ✅ | ✅¹ |
| **Q5_K** | 5 | 176 B / 256 val | ✅ | ✅⁹ | ✅ | ✅¹ |
| **Q6_K** | 6 | 210 B / 256 val | ✅ | ✅⁹ | ✅ | ✅¹ |
| **Q8_0** | 8 | 34 B / 32 val | ✅ | ✅ | ✅ | ✅¹ |
| **F16** | 16 | 2 B / 1 val | ✅³ | ✅³ | ✅⁴ | ✅⁵ |
| **BF16** | 16 | 2 B / 1 val | ✅⁶ | — | ✅⁷ | ✅⁸ |
| **F32** | 32 | 4 B / 1 val | ✅ | — | ✅² | ✅² |

¹ Metal prefill uses a simdgroup GEMM for every quant type (dispatched when
`nt ≥ 2 && (od ≥ 2048 || nt ≥ 9)`); the scalar f32 multi kernels handle decode
(nt==1) and tiny small-od batches. The compute-graph `MetalBackend` dispatches
these kernels **per op** (`quant_matmul_f32_on_gpu_buf`), so every quant type
above runs on the GPU.
² F32 weights are supported on both GPUs: 1-D norms/biases through the norm kernels and 2-D matmul
weights through CUDA's `launch_f32_f32_matmul` and Metal's `kernel_f32_f32_matmul`
([#317](https://github.com/yusiwen/minfer/issues/317)). Before #317 an f32 weight on Metal had no
arm and silently ran the Q4_0 kernel. On Metal the f32 **embedding** table now has its gather arm too
(`kernel_get_rows_f32_embed`, [#660](https://github.com/yusiwen/minfer/issues/660)); before that, an
f32 GGUF panicked at its first forward on a machine with a device even though CI was green.
³ F16 has no block: 2 B per element, so there is no integer dot to run. The CPU
dot is vectorized — AVX2 uses `F16C` (`_mm256_cvtph_ps`) and aarch64 uses
baseline NEON `FCVTL` (`vcvt_f32_f16`) — with an f64 scalar oracle/fallback
(`vec_ops::dot_f16_f32`, `f16_dot_path()`), and the multi-token prefill decodes
each weight row once and threads the row loop through the shared CPU pool
(#141). The AVX2 column marks the hand-written x86 kernel; NEON is folded into
CPU as in every other row.
⁴ CUDA decodes in-register (`f16_f32_matmul_vec` / `_scalar`, `__half22float2`)
and the embedding gather has its own f16 kernel — the weights stay 2 B/element
on the device, which is the point of the format. No MMQ route: MMQ streams
*quantized* bytes and f16 is not one of its formats, so an f16 prefill runs the
f32-activation kernel. **All three supported architectures** (Qwen2/Qwen2.5, Qwen3 and Llama) use it:
[#141](https://github.com/yusiwen/minfer/issues/141) landed the
registration branch and the graph type gate in the qwen2 loader/graph only, so
until [#167](https://github.com/yusiwen/minfer/issues/167) an f16 **Qwen3**
model fell to the CPU on a CUDA build even though these kernels existed; the
loaders now share one registration rule (`models::weight_reg`). The engine's f16
**file** contract is 2-D tensors f16 and 1-D norms/biases f32 (llama.cpp's rule;
`mat_mul_f16`/the f16 embed decode have no f16-norm sibling) — what `minfer
convert --outtype f16` writes.
⁵ Metal registers the raw 2 B/element f16 weights and promotes in-register:
`kernel_f16_f32_matmul` (`src/metal/kernels/f16.metal`) is the f32-activation
matmul and `kernel_get_rows_f16` the embedding gather, both selected by the
`TensorType::F16` arms of `quant_matmul_f32_on_gpu_buf` / `embed_tokens_gpu`
([#164](https://github.com/yusiwen/minfer/issues/164)). The weights stay half
width on the device — no registration-time f32 copy — and, like CUDA, an f16
prefill runs the f32-activation kernel, not a simdgroup GEMM. Both loaders admit
the type, so `weights_on_gpu`'s all-or-nothing check passes and the model is a
Metal model; the file contract above means an f16 norm can never reach a `d*2`
kernel buffer. Measured on `macbook (macOS 27.0.1, Apple
M4 Pro)` (2026-10-06) against the same file's CPU logits: max |Δlogit| 2.4e-3 on
the 0.5B and 7.9e-3 on Qwen3-0.6B (bar 0.05), with an identical greedy
continuation (`[12095, 11, 323, 432]` for Qwen2, `[12095, 13, 576, 6722]` for
Qwen3).
⁶ BF16 weights ([#142](https://github.com/yusiwen/minfer/issues/142)): the CPU
decodes one row at a time (`vec_ops::mat_mul_bf16`, exact
`f32::from_bits(bits << 16)`, then the same `vec_dot_f32` the f16 row path uses)
and the embedding rows in `Op::GetRows`. The decode is a left shift, so there is
no separate SIMD kernel to mark in the AVX2 column (the dot itself is the
vectorized `vec_dot_f32`). `minfer convert --outtype bf16` writes 2-D bf16 /
1-D f32 and is byte-identical to `llama-quantize --pure <f32>.gguf … BF16`
(docs/GGUF-TOOLING.md §4.1.1).
⁷ CUDA registers the raw 2 B/element bf16 words and promotes in-register —
`bf16_f32_matmul_vec` / `_scalar` (the `uint4` word load split by a `bits << 16`
shift, the f16 pair's exact sibling) and `embed_rows_bf16` — selected by the
`TensorType::BF16` arms of `matmul_f32_ptr_layout` / `embed_rows_on_gpu`
([#208](https://github.com/yusiwen/minfer/issues/208); [#141](https://github.com/yusiwen/minfer/issues/141) is the f16 template). The
decode is **exact** (`f32::from_bits(bits << 16)`), so unlike the quantized types
there is no rounding at all; the weights stay half width on the device — no
registration-time f32 copy — and, like f16, a bf16 prefill runs the
f32-activation kernel, not the int8 MMQ GEMM (MMQ streams quantized bytes and
bf16 is not one of its formats). Both loaders admit the type through the shared
`models::weight_reg::cuda_weight_reg` rule, so `weights_on_cuda`'s all-or-nothing
check passes for **every** supported architecture and the graph's `BF16` matmul /
embed nodes are assigned `Backend::CUDA`; the 1-D side is the file contract above.
bf16 does not fuse: `cuda::concat_rows` has no 2 B/element arm,
so the `attn_qkv` / `ffn_gu` concat copies are not registered and the unfused
matmul chain runs. Measured on a GB10 (2026-10-06, `dgxspark`): a 0.5B bf16 GGUF
registers the device-weight figure recorded in §"f16 and bf16 weights" (the same
number as its f16 twin, i.e. the
2 B/element claim is real), 169 bf16 matmul + 1 embed nodes on CUDA, device-vs-CPU
max |Δlogit| **7.82e-5** absolute / **4.24e-6** relative (bar 0.01 / 1e-3) with an
identical greedy continuation `[12095, 13, 1084, 374]`.
⁸ Metal registers the raw 2 B/element bf16 words and promotes in-register:
`kernel_bf16_f32_matmul` (`src/metal/kernels/bf16.metal`) is the f32-activation
matmul and `kernel_get_rows_bf16` the embedding gather, both selected by the
`TensorType::BF16` arms of `quant_matmul_f32_on_gpu_buf` / `embed_tokens_gpu`
([#208](https://github.com/yusiwen/minfer/issues/208), the **Metal half**; the
CUDA half is footnote 7). Its own kernel, not a dtype flag on the f16 one — bf16
and f16 are different 2 B/element layouts, so a shared kernel would branch per
element in the hottest device kernel. The weights stay half width on the device
— no registration-time f32 copy — and, like CUDA/f16, a bf16 prefill runs the
f32-activation kernel, not a simdgroup GEMM. Both loaders' Metal arm
(`matches!(ttype, F32 | F16 | BF16)`) admits the type, so `weights_on_gpu`'s
all-or-nothing check passes and the model is a Metal model; the file contract above
covers the 1-D side. bf16 does not fuse (the fused device forms
are CUDA-only). Measured on a Mac (2026-10-06, `macbook (macOS 27.0.1, Apple
M4 Pro)`) against the same file's CPU logits: 169 bf16 matmul + 1 embed nodes
all on `Backend::METAL`, the same device-weight figure, max |Δlogit| **1.889e-3**
absolute / **1.025e-4** relative (bar 0.05 / 5e-3), with an identical greedy
continuation `[12095, 13, 1084, 374]`.

⁹ The K-quant dots ([#56](https://github.com/yusiwen/minfer/issues/56), 2026-10-08)
have AVX2+FMA kernels (`src/quants/avx2.rs`) and AVX-512/VNNI variants
(`src/quants/avx512.rs`), dispatched **AVX-512 → AVX2 → scalar** at runtime
(`MINFER_NO_AVX512=1` drops to AVX2, `MINFER_NO_AVX2=1` to scalar — the x86
counterparts of `MINFER_NO_NEON`; `MINFER_NO_F16_ROWB=1` is the A/B control for
the f16 row-block weight dot) and gated **bitwise** against the scalar
reference (`quants::avx2_correctness`). The AVX2 column marks the hand-written x86
kernel; NEON is folded into CPU as in every other row.

**CUDA notes**: prefill (`nt ≥ 9`) runs the default int8 tensor-core MMQ path
for the quantized types: Q8_0 on the pad48 panel, Q4_K/Q6_K on the raw-NB
kernels, and **Q5_K on the raw-decode NB kernel (default-on since #1022
phase 1; whole 256-k rows, optional `MINFER_MMQ_Q5K_DSC` W_dsc plane: MatMul weights only,
opt-in, 91.00 MiB / 1.292 GiB after the #1031 skip)**, and
**Q4_0/Q4_1/Q5_0/Q5_1 on the raw-NB legacy decode arm (default-on since #1022
phase 2; whole 256-k rows, coalesced raw k-tile staging, Q5_1 compact sds for
two blocks/SM, mode-1/mode-2 producer fusion and skip-write)**. The
f32-activation kernels cover every type, and decode (nt==1) uses the dp4a MMVQ
kernels (Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K with shape gates; Q5_0 is the raw-22B
path since #1111, no plane). Q5_K/legacy require `id % 32 == 0`
for the generic/MMVQ path. Legacy raw-NB and the Q8_0 panel now accept any whole
32-value block K (`id % 32 == 0`) with zero-padded tail k-tiles (#1068, record
194), so Qwen2.5-0.5B's hidden 896 uses the fast paths (GB10 Q4_0 0.9834×,
Q4_K_M 0.9571×, Q5_K_M 1.1439× vs llama; A2000 0.879–0.927×, #1074);
Q5_K/Q4_K/Q6_K raw-decode still require whole 256-k rows, so a non-256 tensor
of those types (none in the cached 0.5B files) falls back to generic.
Mode-1 producer fusion and `TAIL8` staging (#1074, record 195) then take the
0.5B cells to GB10 **1.059× / 1.054× / 1.154×** (Q4_0/Q4_K_M/Q5_K_M) and A2000
**0.928× / 0.932× / 0.932×** (A2000 residual accepted).
Q4_0/Q5_0 nibble centering now uses an exact SWAR sequence instead of the
emulated `__vsubss4`, and whole-tile Q4_0 shapes use a `FULL` staging
specialization (#1065, record 196): GB10 7B Q4_0 recovers to **1.0008×
pre-#1039 / 1.0142× master**, with Q5_0 kept on SWAR only.
[#1072](https://github.com/yusiwen/minfer/issues/1072) (record 197) extends the
K-quant mode-2 skip-write window to Q5_K under `MINFER_MMQ_Q5K_NB`: the dense
Q5_K/Q6_K mix no longer clears `nb_bt_only` when Q5_K's raw-NB gate holds, so
its RMSNorm/SwiGLU producers skip their f32 output. A2000 0.6B Q5_K_M reaches
**0.9926× llama** (11,774.8 vs 11,863.1; **+3.75 %** over current master), Q5_0
is **1.0034×** (already fixed by #1065's SWAR center), and Q5_1 stays at
**0.9713×** as the accepted residual (the `FULL` LEG4 experiment regressed at
0.9920× and was rejected; the common attention-output prepass is a follow-up).
GB10's 11-cell regression gains on Q5_K_M 0.6B (**1.0841×**) and 7B
(**1.0853×**), with the other nine cells 0.9911–1.0010.
[#1081](https://github.com/yusiwen/minfer/issues/1081) (record 198) then fuses
the K-quant/legacy attention-output `pad40_t` prepass into the causal FA prefill
epilogue via `PAD40OUT` and `fused_a_pad40` (strict raw-NB consumer window,
whole-256 attention width; mode 2 skips the f32 output, mode 1 keeps it). The
standalone `quantize_q8_0_pad40_t` launches drop **56 → 0** over two passes:
A2000 Q5_K_M **+2.69 %**, Q5_1 **+2.82 %** (0.9963× llama), Q5_0 +2.54 %,
Q4_0 +2.67 %, Q4_1 +2.79 %, Q8_0 +0.08 %; GB10 Q5_K_M **+3.46 %**, Q4_0
**+4.05 %**, Q5_0 +3.32 %, Q4_1 +3.57 %, Q4_K_M +3.98 %, Q6_K +4.16 %, Q5_1
+2.15 %, Q8_0 +0.43 %. All bars pass and identities are identical; non-256
attention widths (0.5B 896) keep the standalone prepass (#1084).
[#1084](https://github.com/yusiwen/minfer/issues/1084) (record 199) extends the
same epilogue to non-256 attention widths: a separate `PAD40TAIL` template
zero-fills the padded tail chunks so Qwen2.5-0.5B (hidden 896) can fuse its
legacy raw-NB `attn_output` mode 1, while the whole-256 `PAD40OUT` kernels keep
byte-identical SASS and mode-2 skip. Pure-legacy 0.5B Q4_0/Q5_0/Q5_1 drop
`quantize_q8_0_pad40_t` **48 → 0** launches; the mixed HF Q4_K_M/Q5_K_M files
drop **72 → 24** (their 12 Q8_0 `attn_v` layers keep a q/k prepass). GB10 0.5B:
Q4_0 **+1.59 %**, Q5_0 +1.57 %, f6 Q5_1 +1.64 %, Q4_K_M +1.82 %, Q5_K_M
+1.45 %; A2000: Q4_0 **+1.27 %**, Q5_0 +1.22 %, f6 Q5_1 +1.44 %, Q4_K_M
+1.28 %, Q5_K_M +1.21 %. All pre-registered bars pass; whole-256 controls
0.998–1.008×, identities, SASS identity and tests green. The Q5_1 cell uses the
F6 pure reference (tied embedding) because the official HF repository has no
Q5_1 file; non-256 Q8_0 attention output remains on its own path.

[#1087](https://github.com/yusiwen/minfer/issues/1087) (record 200) fuses the
mixed `attn_norm` producer for the same HF Q4_K_M/Q5_K_M files: a strict
mode-1 legacy+Q8_0 window lets the existing RMSNorm producer write f32 +
`pad40_t`, so `quantize_q8_0_pad40_t` and `rms_norm_f32` drop **24 → 0** over
two passes (total launches 1212 → 1188 / 1210 → 1186) while the Q8_0 v panel
path is unchanged. The wall gain is only **0–0.35 %** (GB10 Q4_K_M 1.0001×,
Q5_K_M 1.0114×; A2000 Q4_K_M 1.0001×, Q5_K_M 1.0035×); the pre-registered
≥1.010 mixed-cell bar was missed on A2000 and accepted on the launch-count
basis, with the dual-plane follow-up in
[#1090](https://github.com/yusiwen/minfer/issues/1090). Non-256 Q8_0
attention output (`Q8OUT`) and non-256 Q8_0 producer fusion remain
whole-256-only; no 0.5B Q8_0 cell is added.

**GPU grouping note**: the old whole-layer `layer_gpu` path required all 7
weight matrices in a layer to share one quant group (all-Q4 or all-QK). Otherwise
it fell back to CPU. The compute-graph path (default) has **no such
restriction**: backend assignment is per op, so mixed-group layers run fully
on the GPU. `Raw` weights are not supported on GPU and select the CPU backend
for those ops.

### KV Cache Storage Type by Backend

`MINFER_CACHE_TYPE` picks the **KV cache** element type. This is a separate
axis from the weight type above: `graph/kvformat.rs` is the single authority,
and the answer to "can this backend read it" is the registry's
`reads_packed_kv`. A value the backend has no kernel for is **refused at load**,
never silently mapped to f32.

| `MINFER_CACHE_TYPE` | Cell | CPU | CUDA | Metal |
|---|---|:---:|:---:|:---:|
| `f32` (default) | 4 B/element, f32 | ✅ | ✅ | ✅ |
| `f16` | 2 B/element in the f32-shaped region | → f32 | ✅ | ✅ |
| `q8_0` | packed Q8_0 blocks, 34 B per 32 elements, cell padded to whole f32 words | ✅ (C4 S1+S2) | ✅ (C4 S2b) | ✅ (C4 S2b, #310 enabled) |

Notes:

- **`f16` on the CPU resolves to `f32`** — the CPU has no f16 KV kernel, and an
  env var set for a GPU run must not break a CPU one.
- **The default on CUDA/Metal is the model's own auto policy** (f16 when
  `n_layers × n_kv_embd ≥ 8192`, i.e. the 7B class, f32 for small models); the
  table's "default" row is the *region shape*, which f16 does not change.
- **The auto policy never selects `q8_0`** — the packed cache stays an explicit
  opt-in (`MINFER_CACHE_TYPE=q8_0`); the decision, the per-class numbers and the
  rejected alternatives are in
  [record 223](./cuda_optimization_steps/223-q8-0-kv-stays-opt-in.md) (#849).
- **Q8_0 is the packed one**: 3.76× smaller than f32 and 1.88× smaller than the
  f16 auto policy. On CUDA a Q8_0 decode runs the layout-tagged split-K kernel
  together with the **packed fused QKV epilogue** (`attn_bias_rope_store_q8_0`,
  #144), and a prefill at head dim 128 runs the **packed FA prefill** — its
  f16-tile staging dequantizes each packed block, so the tensor-core route is
  offered for a packed cell too (#144: Qwen3-0.6B `pp2048` 564.5 → 8231.1 tok/s).
  Still off their tuned route, and stated: the verify band (`1 < nt ≤ 16`) takes
  the general layout-tagged kernel; the hybrid 4-warp decode dispatch has a packed
  q8_0 sibling at hd 128 since [#848](https://github.com/yusiwen/minfer/issues/848)
  ([record 222](./cuda_optimization_steps/222-hd128-packed-hybrid.md)). The **`dp4a` packed K dot is not a follow-up** — it landed in
  [#186](https://github.com/yusiwen/minfer/issues/186) (`cc19b4f`, 2026-09-27) as
  the packed decode route, and `docs/ARCHITECTURE-EXECUTION-PLAN.md` §C4 #186
  records it **DONE** with its tolerance class re-measured. The general
  layout-tagged kernel remains the fallback for every packed path. A
  **speculative** session refuses a packed cache outright (its greedy identity
  contract rests on the batched split kernel). See
  `docs/ARCHITECTURE-EXECUTION-PLAN.md` §5 C4 #144 and
  `docs/cuda_optimization_steps/107-c4-packed-q8-kv-cuda.md`. Measured at hd 64 after
  [#633](https://github.com/yusiwen/minfer/issues/633)/[#843](https://github.com/yusiwen/minfer/issues/843)
  (records 111-112): decode **0.970x** f16, i.e. **3.0% faster** (was 1.230x before
  #633/#843); prefill **1.0102x** at 2k and **1.0380x** at 8k, both arms on the FA route since
  [#845](https://github.com/yusiwen/minfer/issues/845) (record 115 — 4.32x/5.22x over the legacy
  body, which is what made the ratio fall); at hd 128 prefill is **1.0206x** since
  [#858](https://github.com/yusiwen/minfer/issues/858) stages the packed window once per layer
  instead of once per query tile (record 116), and decode is **1.0666x throughput**
  (q8_0 6.7 % faster; 0.94x latency) since [#848](https://github.com/yusiwen/minfer/issues/848)
  gave the packed cell the 4-warp hybrid body ([record 222](./cuda_optimization_steps/222-hd128-packed-hybrid.md);
  was 0.9758x, 2.4 % slower); Metal's packed decode is a separate
  1.20x / 1.10x ([#844](https://github.com/yusiwen/minfer/issues/844)).
- **Metal ([#310](https://github.com/yusiwen/minfer/issues/310)) — enabled.**
  `kernel_store_kv_q8_0` writes the same bytes as the CPU quantizer. Two read mechanisms cover every
  attention shape, selected by the pure `crate::metal::packed_attn_route`: **mechanism A** reads packed
  cells natively in the decode flash family (`kernel_flash_attn_ext_q8_0` / `_hd128_q8_0`, `nt == 1`,
  `hd ∈ {64,128}`); **mechanism B** dequantizes the needed window into a transient **f32** stage
  (`kernel_dequant_kv_q8_0_to_f32`) and runs the unchanged f32 prefill / windowed-flash family. The
  classic `kernel_gqa_attn_q8_0` / `_window_q8_0` / `_map_q8_0` remain the fallback for a small/odd
  `hd`, an `nt == 1` explicit window and any `MINFER_NO_*` opt-out. `READS_PACKED_KV` is now **true**,
  so `MINFER_CACHE_TYPE=q8_0` loads and runs on Metal. The memory win is 3.76×; the measured speed
  (`macbook (macOS 27.0.1, Apple M4 Pro)`, 2026-10-08, `minfer bench -p 1024 -n 64 -r 3 --n-ctx 2048`,
  3 interleaved runs, medians; f16 baseline): Qwen3-0.6B `pp1024` 4844 → 4683 tok/s (0.967×) and `tg64`
  193.5 → 176.6 (0.913×), Qwen2.5-0.5B `pp1024` 6175 → 6154 (0.997×) and `tg64` 295.7 → 245.5 (0.830×);
  region sizes 58 720 256 → 15 597 568 B and 6 291 456 → 1 671 168 B (both 3.76×). **Since
  [#844](https://github.com/yusiwen/minfer/issues/844) the decode arm fuses the QKV projection**
  (both the concat class and, since the mixed-quant epilogue landed, class 2), which is where most of
  the packed decode penalty lived: `-p 8 -n 64 -r 3`, 3 interleaved rounds, medians, 2026-11-24 —
  Qwen2.5-0.5B `tg64` f16 3 020.4 µs/token → q8_0 3 145.2 (**1.041×**), `-p 2048` 3 451.3 → 3 685.0
  (**1.068×**); Qwen3-0.6B `-p 8` 4 255.3 → 4 538.0 (**1.066×**), `-p 2048` 5 633.8 → 5 644.3
  (**1.002×**) — and the fused arm is **bit-equal** to the unfused chain. Record:
  [`cuda_optimization_steps/113`](./cuda_optimization_steps/113-c4-packed-decode-metal-fused-epilogue.md).
  The residual is the packed **read** path, not node count ([#1153](https://github.com/yusiwen/minfer/issues/1153)). The stage is f32, not
  f16: f16 staging's second rounding was measured to amplify to 16.9 logit delta on Qwen3-0.6B over 8
  decode steps, outside the inherited C4 class; f32 staging restores it (1.28 / 0.36) at parity speed.
  `docs/METAL-BACKEND-DESIGN.md` §4.4 records the mechanisms, the measurements and the gates.
- **A Q8_0 cell width must be a whole number of 32-element blocks** (so `n_kv_embd
  % 32 == 0`, which every supported architecture satisfies); `ensure_kv` refuses
  anything else.
- **The KV *write/move* side** (`Backend::copy_cells` for C3 compaction / C8a
  prefix copy / C8b S3 copy-on-write, and `GraphAllocator::copy_kv_to_cpu` for the
  C2 shift and C5 sessions) is implemented on all three backends since #44 part
  (b): Metal moves rows one at a time with `MTLBlitCommandEncoder` in the
  overlap-safe order and reads its regions back through the registry `host_read`
  hook. A **physical shift of an f16 region** refuses loudly and is pinned by a gate
  ([#306](https://github.com/yusiwen/minfer/issues/306): the host round trip has
  no dequantize → re-rope → requantize map, so the CLI re-renders the retained
  window instead); the per-engine `kv_format` is what
  makes a Metal session describe the width its region really uses.

### Not Yet Supported

| Category | Types |
|----------|-------|
| K-quants | Q2_K, Q3_K, Q8_K |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| Other | Q1_0, TQ1_0, TQ2_0, MXFP4, NVFP4 |

Q5_K and Q5_1 are **fully supported on CPU and both GPU backends**: Q5_K_M
models run at full GPU speed.

## f16 and bf16 weights — the file contract and the measured device deltas

Moved here from `AGENTS.md` (its Support section keeps the one-line summary).

f16 **weights** (F6/#49; device half by [#141](https://github.com/yusiwen/minfer/issues/141) on CUDA, [#164](https://github.com/yusiwen/minfer/issues/164) on Metal): an f16 GGUF runs on **CPU, CUDA and Metal** for **all three supported architectures** (Qwen2/Qwen2.5, Qwen3 and Llama). Both device loaders register the raw 2 B/element weights and the kernels promote in-register; the CUDA side shares one registration rule with the CPU (`models::weight_reg`, which also carries the q4_K `W_dsc` plane gate of [#165](https://github.com/yusiwen/minfer/issues/165)), while the Metal side is the loader's `matches!(ttype, F32 | F16 | BF16)` registration arm (the BF16 arm is #208's Metal half). `Op::MatMul` decodes one f16 weight row at a time (`vec_ops::mat_mul_f16`) and `Op::GetRows` decodes f16 embedding rows; **1-D norms/biases stay f32** — the file contract every producer writes (`minfer convert --outtype f16`, `llama-quantize … F16`, `minfer quantize --type f16`), and the CUDA norm path checks the registered byte length so an f16 norm cannot reach a `d*2` buffer ([#169](https://github.com/yusiwen/minfer/issues/169)). CUDA registers the raw 2 B/element weights and converts in-register (`f16_f32_matmul_vec` / `_scalar`, `embed_rows_f16`); an f16 prefill does **not** enter the int8 MMQ GEMM — it runs the f32-activation kernel. Metal is the same shape: `kernel_f16_f32_matmul` + `kernel_get_rows_f16` (`src/metal/kernels/f16.metal`) are its f32-activation matmul/embed, selected by the `TensorType::F16` arms of `quant_matmul_f32_on_gpu_buf` / `embed_tokens_gpu`, and its prefill runs that same f32-activation kernel (no simdgroup GEMM). `minfer quantize` supports q4_0/q4_1/q5_0/q5_1/q8_0, the K-quants q4_K/q5_K/q6_K **and the mixtures q4_K_M/q5_K_M** (per-tensor byte-identical to `llama-quantize`: the uniform K-quants' reference is `llama-quantize --pure`, a mixture's is the bare spelling, and since [#203](https://github.com/yusiwen/minfer/issues/203) the mixture arm also reproduces llama.cpp's ftype-independent `OUTPUT`/tied-embedding branch — the resolution order and the measured histograms are in [`GGUF-TOOLING.md`](./GGUF-TOOLING.md) §2.2/§4.2.1, the decision in [ADR-0060](./adr/0060-a-mixture-is-a-per-tensor-policy-and-the-output-branch-runs-for-every-ftype.md)), f16 and f32, and refuses every type without an encoder by name ([#140](https://github.com/yusiwen/minfer/issues/140)); a K-quant row that is not a multiple of 256 is demoted the way llama.cpp's `tensor_type_fallback` does it, and so is a legacy target's row that is not a multiple of 32 (to `f16`, never a copy of the source type — [ADR-0041](./adr/0041-a-row-that-cannot-take-the-targets-block-is-demoted.md)); `--type f16` keeps 1-D tensors f32, `--type f32` writes every tensor f32. The gate **inputs** are recorded: `tests/fixtures/f6-fixtures.json` carries one entry per cached artifact content (path, bytes, sha256, the exact producer command, the producer identity — minfer commit, or llama.cpp commit + compiler + effective `-ffp-contract` — date and an absolute box label), `scripts/check_f6_fixtures.py` audits that manifest in CI, verifies the whole cache where it exists, and — since [#345](https://github.com/yusiwen/minfer/issues/345) — re-runs a recorded producer with `--regenerate` and re-records the content identity it produces (idempotently; a `llama-quantize` reference, or a `minfer` entry whose recorded commit is not the one that runs, is refused by name rather than re-recorded), and every F6 gate verifies the fixture it resolves (`src/tooling/tests/f6_fixtures.rs`) so a stale or replaced reference refuses the run by name and digest instead of being compared against — [#205](https://github.com/yusiwen/minfer/issues/205).

bf16 **weights** ([#142](https://github.com/yusiwen/minfer/issues/142)): `minfer convert --outtype bf16` writes 2-D bf16 / 1-D f32, f32→bf16 being **round-to-nearest-even** (`ggml_compute_fp32_to_bf16`, NaN forced quiet; `general.file_type = 32` = `LLAMA_FTYPE_MOSTLY_BF16`). The CPU decodes one bf16 weight row at a time (`vec_ops::mat_mul_bf16`, exact `f32::from_bits(bits << 16)`, then the same `vec_dot_f32` the f16 row path uses) and `Op::GetRows` decodes bf16 embedding rows; `TensorType::BF16` is the new type the loader maps `GgmlType::BF16` to. **CUDA registers bf16 since [#208](https://github.com/yusiwen/minfer/issues/208)'s CUDA half** — `models::weight_reg::cuda_weight_reg` answers `Raw` for it (the f16 arm's sibling: 2 B/element, no f32 copy, `clear_nb_bt_only`), `Op::MatMul` takes the `TensorType::BF16` arm of `matmul_f32_ptr_layout` (`bf16_f32_matmul_vec` when `id % 8 == 0`, else `_scalar`; both shift `bits << 16` in-register, which is exact) and `Op::GetRows` the BF16 arm of `embed_rows_on_gpu` (`embed_rows_bf16`), and both loaders' CUDA branch admits the type through that one shared rule, so the all-or-nothing gate answers `Cuda` for **every** supported architecture. bf16 is not an MMQ format, so its prefill runs the f32-activation kernel; `cuda::concat_rows` has no 2 B/element arm, so the `attn_qkv`/`ffn_gu` concat copies are not registered and bf16 runs unfused. Measured on GB10 2026-10-06 (`dgxspark`, `scripts/cuda_test.sh` device gate `f208_bf16_weights_run_on_the_cuda_device`): 0.5B bf16 registers 942.4 MiB of device weights (the f16 twin's number), 169 bf16 matmul + 1 embed nodes all assigned `Backend::CUDA`, device-vs-CPU max |Δlogit| **7.82e-5** absolute / **4.24e-6** relative (bar 0.01 / 1e-3), greedy `[12095, 13, 1084, 374]` identical. **Metal registers it too since [#208](https://github.com/yusiwen/minfer/issues/208)'s Metal half** — `kernel_bf16_f32_matmul` + `kernel_get_rows_bf16` (`src/metal/kernels/bf16.metal`, the `pl_bf16_f32` / `pl_get_rows_bf16` pipelines) are its f32-activation matmul/embed, selected by the `TensorType::BF16` arms of `quant_matmul_f32_on_gpu_buf` / `embed_tokens_gpu`, and both loaders' Metal arm is now `matches!(ttype, F32 | F16 | BF16)`, so `weights_on_gpu` passes and every supported architecture answers `Device::Metal`. Measured on a Mac (`macbook (macOS 27.0.1, Apple M4 Pro)`, 2026-10-06, device gate `f208_bf16_weights_run_on_the_metal_device`): the 0.5B bf16 file's 169 bf16 matmul + 1 embed nodes are all assigned `Backend::METAL`, 942.4 MiB of device weights, device-vs-CPU max |Δlogit| **1.889e-3** absolute / **1.025e-4** relative (bar 0.05 / 5e-3), greedy `[12095, 13, 1084, 374]` identical. The writer is **byte-identical to `llama-quantize --pure <f32>.gguf … BF16`, 290/290 tensor payloads** (169 BF16 2-D, 121 F32 1-D; docs §4.1.1 — the reference is cast from the *f32* conversion, because bf16→f16 is lossy below 2^-14 and the f16 file cannot carry those values). On the bf16-source 0.5B, bf16-vs-f16 CPU logits differ by max **2.29e-5** / **1.24e-6** relative (not bitwise — the f16 file's 123 024 subnormal weight values are the whole difference) with an **identical greedy continuation** `[12095, 13, 1084, 374]`.

## Operator Coverage by Backend

`supports_op` decides at graph-build time which backend runs each node
(`docs/ARCHITECTURE.md` §5). This table is the contract, generated from the
three implementations; keep it in step with them.

The table's concrete **F32 `Op` rows** are pinned by
`graph::op_matrix::support_table_matches_support_matrix_doc`, which fails when a
backend's `supports_op` disagrees. Each backend column is checked wherever it is
compiled in. Two kinds of row it *cannot* check, so they are prose plus their
own gates: the **composite rows** (one line spelling several ops) and the
**capability nuances that are not an `Op` field** — a *partial* `View` at offset
0 (the allocator backstops it; `supports_op` sees only the offset), the
set-valued `kv_map` attention window (`Device::gathers_attn_map`), and a packed
`q8_0` KV region (`BackendCaps::reads_packed_kv`).

| Operator | CPU | Metal | CUDA |
|---|:---:|:---:|:---:|
| `Input`, `KvcacheLoad`, `View`/`Reshape`/`Permute` | ✅ | ✅ | ✅ |
| `Add`, `Mul`, `Silu` | ✅ | ✅ | ✅ |
| `RmsNorm`, `QkNorm` | ✅ | ✅ | ✅ |
| `MatMul` | ✅ | ✅ | ✅ |
| `GetRows` (embedding, tail rows) | ✅ | ✅ | ✅ |
| `View` with `offset != 0` or a partial window (D1) | ✅ | ❌ | ✅ — Metal's kernels take a buffer and a length with no element offset, so it can express exact views only: a **standing design limit**, not a pending port (G5 landed the attention window and the KV cell store, *not* offset views — `Op::View { offset, .. } => *offset == 0`); it is what keeps the hand-written `Op::FusedFFN` on Metal (§D3). The allocator backstops the partial case, which `supports_op` cannot see |
| `Attn` | ✅ | ✅ | ✅ |
| `Attn` with `explicit_span` (a window that starts at a non-zero cell, or several sequences in one batch) | ✅ | ✅ | ✅ — the one-range `attn_span` window is read on all three backends (Metal's `kernel_gqa_attn_window_f32/_f16` landed in #44 part (a), and #44 part (b) gave Metal the matching write/move side so a batched and compacted multi-sequence run serves; CUDA's E1b instantiation is **device-verified** on GB10, including a bitwise batch-order-invariance gate). The set-valued `kv_map` window is read on all three backends too: CPU/CUDA always did, and Metal's sibling `kernel_gqa_attn_map_f32/_f16` landed in [#362](https://github.com/yusiwen/minfer/issues/362) (`Device::gathers_attn_map` is now true for Metal). A packed `q8_0` KV cache is read on Metal too since [#310](https://github.com/yusiwen/minfer/issues/310) (mechanisms A and B), alongside CPU and CUDA |
| `KvcacheStore` | ✅ | ✅ | ✅ |
| `SwiGLU` (fused) | ✅ | ✅ | ✅ |
| `RoPE` non-interleaved | ✅ | ✅ | ✅ |
| `RoPE` llama3 scaling | ✅ | ✅ | ✅ — the per-pair factor table is read from the file and divides each pair's inverse frequency; absent, the kernel evaluates the pre-table expression exactly ([#724](https://github.com/yusiwen/minfer/issues/724), [ADR-0074](adr/0074-the-llama3-rope-table-is-read-from-the-gguf.md)) |
| `RoPE` interleaved | ✅ | ✅ | ✅ — the kernel takes the layout as a parameter (`rope_f32`'s `style`, the same encoding Metal's uses), so Llama 3.x rotates on the device instead of on the CPU ([#735](https://github.com/yusiwen/minfer/issues/735)); the fused QKV epilogues stay NEOX-only |
| `FusedQKV` (decode) | ❌ | ✅ | ✅ |
| `FusedFFN` (decode) | ❌ | ✅ | ✅ |
| `FusedQkvNorm` (Qwen3 decode) | ❌ | ✅ | ✅ |
| `QkvBiasRopeStore` (mixed-quant decode) | ❌ | ✅ | ✅ |
| `Scale`, `Softmax`, `BatchMatMul` | ✅ / ✅ / ❌ | ❌ / ❌ / ❌ | ❌ / ❌ / ❌ |

Notes on the asymmetries: these are the rows where a model's decode path
differs by platform:

- **`FusedQkvNorm` is now on both devices ([#200](https://github.com/yusiwen/minfer/issues/200)).**
  Qwen3 decode fuses one concat matmul + the per-head q/k norm + the no-bias rope/store.
  On CUDA ([#1135](https://github.com/yusiwen/minfer/issues/1135)) the f32/f16 KV concat arm
  folds all of the tail into one `attn_norm_rope_store_f32` launch — **2 launches/layer**
  (5 → 2 on MMVQ decode tiers, 4 → 2 on the f32-kernel tier), bitwise-identical to the
  unfused chain; its packed q8_0 KV arm keeps two in-place `rms_norm` launches +
  `attn_rope_store_q8_0` (4, or 5 with a standalone quantize on MMVQ). Metal keeps
  two `rms_norm_256` launches + `attn_rope_store` (9 dispatches → 4). The CPU column stays
  ❌ — no fused arm has a CPU kernel — so a CPU-only engine keeps the unfused chain. CUDA's
  concat matmul is bit-identical to the three separate ones (the #200 gate asserts it);
  Metal's Q8_0 grouping moves the logits by ~1e-3, so its pinned contract is the same greedy
  token with a 1e-2 bound, as the Metal gate records.
- **The mixed-quant `FusedQkvNorm` descriptor is CUDA-only ([#1109](https://github.com/yusiwen/minfer/issues/1109)).**
  Qwen3-0.6B Q4_K_M's 14 mixed layers (q4_K q/k + q6_K v; the other 14 layers are homogeneous
  q4_K and take the concat class) cannot share a concat matmul, so they run three separate
  matmuls into the `q|k|v` sections followed by one `attn_norm_rope_store_f32` epilogue folding
  both per-head norms, the no-bias rope and the K/V store — 9 launches → 4 per mixed layer,
  bitwise-identical to the unfused chain (f32/f16 KV, hd 128). Metal keeps the unfused chain for
  mixed layers, and a packed q8_0 KV cache does too. The homogeneous concat class runs the same
  epilogue on CUDA f32/f16 KV since #1135; its packed q8_0 KV arm keeps the old chain.
- **`QkvBiasRopeStore` is on both devices since [#844](https://github.com/yusiwen/minfer/issues/844).**
  It is the *mixed-quant* decode epilogue: q/k/v use different quant types (so they
  cannot share `FusedQKV`'s single concat weight), so three separate matmuls (no
  bias) feed one bias×3 + RoPE×2 + store×2 pass. CUDA has fused it since D3-8
  (10 dispatches → 4 per layer). Metal now executes it too: the same
  `kernel_attn_bias_rope_store` the concat class already had is dispatched **once
  per section** (its `(nqt, nkt)` params and the grid select exactly one arm and
  index it from zero — the derivation is in `MpsCommandBuffer::attn_bias_rope_store_section`),
  which takes a mixed-quant layer from 7 nodes / 10 dispatches to 1 node /
  8 dispatches (the two packed stores remain).
  **It is bit-equal to the unfused chain** — the three projections are the same
  matmul nodes, and each section dispatch runs the same instructions on the same
  values as its part of a concat dispatch — pinned by
  `graph::metal_backend::tests::qkv_epilogue`'s four section-vs-concat gates
  (f32, f16, packed, interleaved) and measured end-to-end: fused vs
  `MINFER_NO_FUSE_QKV=1` on Qwen2.5-7B-Instruct Q4_K_M gives 0 differing logits and
  **114 / 114 identical per-layer KV dumps** for both an f16 and a q8_0 cache.
  **What it is worth, measured rather than projected.** On that model
  (`bench -p 8 -n 64 -r 3`, 10 interleaved rounds, medians) the packed arm moves
  **+0.31 %** (≈ 40 µs/token; 8/10 rounds positive, reproduced +0.29 % on an
  independently rebuilt binary), taking the packed-vs-f16 gap from 1.48 % to
  1.29 %. The note that used to sit here projected 6 dispatches × 14 layers and a
  ~1 % ceiling, and the **ceiling is what the measurement found**: the whole QKV
  fusion on this model — both classes, `MINFER_NO_FUSE_QKV=1` as the control —
  is worth only 1.2–1.6 %, because a 7B decode is weight-bandwidth-bound
  (~20 ms/token) and the host encode is ~0.2 ms of it (`MINFER_OP_PROFILE=1` per-op
  host-encode totals on that model — not per-label dispatch counts; Metal has no
  per-op device profiler, so the 6-dispatches-per-layer figure comes from the
  graph, not from a device measurement). The rest of the packed
  gap is the **read** path, not node count ([#1153](https://github.com/yusiwen/minfer/issues/1153)).
  The port landed because the ticket's premise (a 270–600 µs node-overhead
  slice) had to be tested, and because a bitwise-gated arm is cheap to keep; it
  is **not** a claim of a material speed-up.
  Deferred alternative, still rejected: a scratch `[q|k|v]` concat would need
  mid-split blits; a blit closes the compute pass, so it costs more dispatches
  than the three section dispatches it would save.
- **Interleaved RoPE runs on CPU, CUDA and Metal since
  [#735](https://github.com/yusiwen/minfer/issues/735).** `rope_style_for`
  (`src/models/qwen2/loader.rs:188`) picks `Interleaved` for `llama` and
  `NonInterleaved` for the Qwen families; the fused QKV epilogues stay NEOX-only.
- **`Scale`/`Softmax` are CPU-only and unused.** Attention kernels fuse the
  softmax and carry the scale in `AttnMeta`, so no supported architecture emits
  either node.
- `BatchMatMul` is deferred everywhere (single-output IR) and nothing emits it.

## Supported Model Architectures

minfer currently supports **three** model architectures.

| Architecture | Variants | Status | Detection Key |
|-------------|----------|:------:|---------------|
| **Qwen2** | Qwen2, Qwen2.5, DeepSeek-R1-Distill-Qwen | ✅ Fully supported | `general.architecture = "qwen2"` |
| **Qwen3** | Qwen3 (dense: 0.6B–32B) | ✅ Fully supported (CPU + GPU) | `general.architecture = "qwen3"` |
| **Llama** | Llama 3.1/3.2/3.3 (dense) | ✅ Fully supported (shares the dense Qwen2 loader and graph) | `general.architecture = "llama"` |

Qwen3 support: dense architecture only (no MoE / hybrid-SWA / VL variants yet).
The dense models reuse the Qwen2 graph with two deltas: the head dim is read
from `qwen3.attention.key_length` (decoupled from `n_embd / n_head`) and Q/K go
through a per-head RMSNorm (`blk.{i}.attn_q_norm` / `attn_k_norm`) before RoPE.
See [QWEN3-SUPPORT-PLAN.md](./QWEN3-SUPPORT-PLAN.md) for the design and
verification record.

### How Architecture Detection Works

minfer reads the `general.architecture` string from the GGUF metadata header.
The exact values `"qwen2"`, `"qwen3"` and `"llama"` (case-sensitive) are
accepted; any other value produces a clear error:

```text
Unsupported architecture: 'gemma3'
```

`llama` (Llama 3.1/3.2/3.3 dense) shares the dense Qwen2 loader and graph. The
loader reads `llama.*` metadata, ties `output.weight` to `token_embd` when the
file has no separate lm_head, and tolerates a missing attention bias. The file
decides two things the loader follows: the **rope layout** — Llama rotates pairs
of consecutive head values (`Interleaved`) while the Qwen families rotate the
two halves (`NonInterleaved`, NeoX) — and the stop set
(`tokenizer.ggml.eot_token_id`/`eom_token_id`, or the vocabulary's
`<|eot_id|>`/`<|eom_id|>`).

**RoPE scaling types** ([#724](https://github.com/yusiwen/minfer/issues/724), [ADR-0074](adr/0074-the-llama3-rope-table-is-read-from-the-gguf.md)):
`llama3` is supported, and it is read from the file rather than re-derived. Three
spellings reach the same per-pair factor table: the global `rope_freqs.weight`
tensor llama.cpp's converter writes (what both cached Llama files carry), a
per-block `blk.N.rope_freqs.weight` (every block must agree; a file that disagrees
is refused), or `{arch}.rope.scaling.type = "llama3"` metadata with `factor`,
`original_context_length` and the band factors. `none` and an absent key mean no
scaling. **`linear`, `yarn` and `longrope` are refused by name**: this engine
implements none of them, and treating one as `none` would rotate every position by
the wrong angle. A model with no table computes exactly the pre-#724 expression,
bit for bit.

The pinned `Llama-3.2-1B-Instruct-Q4_K_M.gguf` decodes on all three backends: [#723](https://github.com/yusiwen/minfer/issues/723) measured `metal` on **547 of 547** graph nodes on a MacBook (macOS 27.2, Apple M4 Pro, 2026-11-05, 98.4 tok/s) and the recorded CUDA golden on GB10, on the same file and the same 32-step loop the real-model gate uses.

The loader will **not** silently misinterpret an unknown architecture: it fails
immediately with a descriptive message.

### Hyperparameter Keys

The loader reads GGUF keys from both the `qwen2.*` and `llama.*` prefixes, so one
loader serves the Qwen2/Qwen3 dense files and the Llama 3.x ones. The
architecture string decides the two contracts that genuinely differ: rope layout
and stop set.

### Adding a New Architecture

See [AGENTS.md](https://github.com/yusiwen/minfer/blob/master/AGENTS.md) for a
step-by-step guide. In brief:

1. Create `src/models/<name>/` with `mod.rs`, `graph.rs`, `loader.rs`
2. Add a `match` branch in `src/models/mod.rs::load_model()`
3. Define `HParams`, `LayerWeights`, and implement the `ModelDef` trait
   (including `build_graph(&self, params) -> ComputeGraph`, which is
   deterministic in params — the graph-reuse invariant)

Architectures that share Qwen2's tensor naming convention (Mistral, Phi)
should be relatively straightforward to port.

## Decisions governing this document

This page is the *current contract*; the decisions behind it are frozen in the ADR corpus:
- [ADR-0013](adr/0013-cpu-quantizes-activations-device-reads-f32.md) — The CPU quantizes activations to Q8_0; a device reads f32
- [ADR-0021](adr/0021-bf16-is-round-to-nearest-even-and-1d-stays-f32.md) — bf16 is a round-to-nearest-even cast, and 1-D tensors stay f32
- [ADR-0005](adr/0005-metal-becomes-a-first-class-backend.md) — Metal becomes a first-class backend
- [ADR-0006](adr/0006-kv-format-is-a-per-engine-gate.md) — The KV storage format is a per-engine gate, not a process-wide global
- [ADR-0020](adr/0020-a-quantized-file-is-byte-identical-or-wrong.md) — A quantized file is byte-identical to `llama-quantize`, or it is wrong
- [ADR-0032](adr/0032-the-packed-kv-staging-window-is-f32.md) — The packed-KV staging window is f32, not f16
