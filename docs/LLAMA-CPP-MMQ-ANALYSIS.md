
## The MMQ staging depth (`MINFER_MMQ_KD`)

The staging depth is the number of 32-element K-chunks that one shared-memory buffer holds (2, 4
or 8, i.e. 64, 128 or 256 K elements). The device chooses it **at startup** from its per-block
shared-memory cap: the rule **maximises resident blocks up to four**, then picks the largest depth
at that count. Records 129/131: on an idle GB10 `kd=4` beats `kd=8` by 8.5% and `kd=2` beats
`kd=4` by 2.2%; the opposite reading for 4-vs-8 came from a *loaded* device.
`MINFER_MMQ_KD=2|4|8` forces a depth, and the log line says so, names the chosen value and says
whether two blocks fit. Any other value is refused and the selector's answer is used instead.
Record 130 has the templating and the measurement.

## The q8_0 panel kernel (`MINFER_MMQ_Q80_PANEL`)

Off by default; it needs `MINFER_MMQ_Q80_PAD48=1` to have a plane to read. It routes q8_0 prefill onto the
**wide raw kernel's `Q80` arm** (128-token × 128-row tile, `ldmatrix.x4`, two 16-byte copies per padded
block); see record [150](./cuda_optimization_steps/150-q80-panel-kernel-win.md): `attn_q` cycles −53.8 %,
`ffn_down` −50.2 %, `pp2048` **1.419×**, bit-identical.

## The q8_0 padded weight plane (`MINFER_MMQ_Q80_PAD48`)

Off by default. When set, the loader registers a **48-byte padded** q8_0 weight plane *instead of* the
chunk-major one: `payload[32]` at offset 0, the f16 scale at 32, zero pad to 48 (record
[148](./cuda_optimization_steps/148-pad48-plane-p0.md)). A panel kernel can transport this plane with
16-byte `cp.async`/`ldmatrix` granules; the 34-byte GGUF block puts the payload at a 2-mod-4 offset,
which record [147](./cuda_optimization_steps/147-q80-raw-arm-geometry.md) measured as unusable for aligned
transport. The native kernel reads the plane through a dedicated branch (record
[149](./cuda_optimization_steps/149-pad48-plane-p1.md)). The plane costs +41 % over the raw bytes but
**−29 %** against the raw + chunk-major holding, and no performance claim is attached to it yet
(#955 P2).

## The q8_0 chunk-major weight plane (`MINFER_MMQ_Q80_KMAJOR`)

Off by default (record 126). With it on, a q8_0 weight is registered a second time in chunk-major
order: the blocks of one 32-k chunk for every row are contiguous. The prefill GEMM's B staging can
then read a chunk as one coalesced run (32-k chunk sectors −10.9%, `pp2048` +4.4%), at the cost of
+100% of the q8_0 weight bytes. The raw registration stays for every other consumer.
# llama.cpp MMQ — quantized-weight int8 tensor-core matmul: structure, numerics, SASS census, and minfer contrast

This document consolidates the established facts about llama.cpp's MMQ ("matrix-matrix
quantized") GEMM from minfer's CUDA optimization campaign (P6 r6–r25, `docs/CUDA_OPTIMIZATION.md`),
checked line by line against the source. It is the analysis side of the "why is llama.cpp MMQ
fast" question. The empirical records it consolidates are the r20 stall table and the r25 SASS
opcode-class census, both reproduced verbatim below.

**Sources.** llama.cpp at `ca3d5a3e1` (matches the `mul_mat_q<12,128,0>` that was profiled):
`ggml/src/ggml-cuda/{mmq.cuh, mmq-vec-dot.cuh, mmq-load-tiles.cuh, mma.cuh,
mmq-config-ampere.cuh, mmq.cu, quantize.cu}`, plus `ggml/src/ggml-common.h` and
`ggml/src/ggml-quants.c`. minfer at the r25 HEAD: `src/cuda_kernels.cu`
(today `src/cuda/kernels/mmq_raw.cu`; `mmq_raw_wide_nt_kernel<KDR>` + `mmq_stage_b`). Where the
campaign document and the source disagree, the discrepancy is listed in §Corrections rather than
silently repeated. The post-r25 audit re-checked this write-up against the source line by line;
its corrections are the resolved items in §Corrections.

Reading convention: `x` = src0 = the **weight** matrix (only quantized tensors reach MMQ, and it
stays RAW in smem); `y` = src1 = the **activation** tokens (quantized to q8_1 on the device);
`dst` is the fp32 output. In `mul_mat_q_process_tile`, the weight tile is `tile_x` and the
activation tile is `tile_y` (mmq.cuh:889-891).

---

## 1. Scope & dispatch

MMQ is the quantized-weight path for `ggml_mul_mat` on CUDA. It runs the integer tensor-core MMA
(`mma.m16n8k32.s32.s8.s8.s32`) directly over the raw quantized weight bytes and a q8_1-quantized
copy of the activations, instead of dequantizing the weights to f16 and running an f16 wmma GEMM.
No weight is materialized as f32 or f16 anywhere in the hot loop, unlike minfer's default 8p f16
wmma path.

**Which file implements it.** `ggml-cuda/mmq.cuh` holds the kernel and launch, `mmq-vec-dot.cuh`
the per-warp dot and accumulate, `mmq-load-tiles.cuh` the weight staging, `mma.cuh` the tile/mma
wrapper, `mmq-config-*.cuh` the per-arch config tables, and `mmq.cu` the host dispatch. The
`mul_mat_q` kernel family is the entry point (mmq.cuh:952-1237).

**When it dispatches.** `ggml_cuda_should_use_mmq` (mmq.cu:259-386) decides. For Q4_K the type
is in the supported switch (mmq.cu:277). On NVIDIA the decisive rule is **Turing+**: `if
(turing_mma_available(cc)) return true;` (mmq.cu:312-314). That means on GB10 (Blackwell, sm_121;
`turing_mma_available` = NVIDIA && highest-compiled-arch ≥ Turing, common.cuh:404-406) MMQ is
chosen **unconditionally** for every supported quantized type, at any batch size. (Unconditionally
*for the MMQ-vs-cuBLAS question*: the `ggml_cuda_mul_mat` chain upstream asks MMVQ first for
ne11 ≤ 8, so small batches never reach this predicate; see §12 for the full chain and the MMVQ
kernel structure.) The "prefill threshold" framing is therefore an AMD-only idea. The
`ne11 < MMQ_DP4A_MAX_BATCH_SIZE (=64)` gate (mmq.cu:327, constant at mmq.cuh:8) sits **inside the
NVIDIA-only branch** (`if
(GGML_CUDA_CC_IS_NVIDIA(cc))`, mmq.cu:326-328) and applies only when `turing_mma_available` is
false. The AMD/RDNA gates are **separate** (mmq.cu:330-385, incl. the `ne11 <= 128/256` RDNA branch
at mmq.cu:337-345). On GB10 the only extra requirement is ≥48 KiB per-block smem (mmq.cu:303-310).

**Ubatch shape.** The "nt-512" the campaign profiled is not a dispatch threshold. It is the ubatch
size that llama.cpp splits the prefill into. `-p 2600` becomes 512-token ubatches
(llama-bench: `-p 2600 → 512-token ubs`), so each `mul_mat_q` sees src1→ne1 = 512 tokens, which is
4 `J=128` token tiles (`ntx = 512/128 = 4`). The campaign profiled `mul_mat_q<12,128,0>` at exactly
this shape.

**The q4_K instantiation.** The profiled kernel is `mul_mat_q<GGML_TYPE_Q4_K, 128, false>`
(= `<12,128,0>`: type 12 = Q4_K, J=128, fallback=0). Its config comes from
`ggml_cuda_mmq_get_config_ampere` (mmq-config-ampere.cuh:172):
`CASE(GGML_TYPE_Q4_K, 256, 1, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, true, false)`
→ **nthreads=256, occupancy=1, I=128 (od-rows), J=128 (tokens), sram_layout=Q8_1,
K_vram=MMQ_ITER_K=256, stream_k=true, fallback=false.** Per `ggml_cuda_mmq_config`
(mmq.cuh:165-178), I is the SRAM tile width in src0→ne1 / dst→ne0 (the od-dim), J is the SRAM tile
width in src1→ne1 / dst→ne1 (the token dim), sram_layout is the weight-tile byte layout, and K_vram
is the logical K per inner loop (= MMQ_ITER_K = 256, mmq.cuh:9). `fallback` toggles out-of-bounds
guards in the od direction (selected at mmq.cuh:1560-1566 by `nrows_x % 128 == 0`).

**MoE batch edge cases.** `ggml_cuda_mul_mat_q` has a second (MoE, `ids != nullptr`) arm
(mmq.cu:179-256) that differs only in how it gathers and scatters the activation rows. It builds an
`ids_src1`/`ids_dst` inverse map plus `expert_bounds` (mmq.cu:187-189) via
`ggml_cuda_launch_mm_ids_helper` (mmq.cu:200-201). For the gate/up broadcast case
(`dedup_bcast = ne11 == 1 && n_expert_used > 1`, mmq.cu:193), it quantizes each token once and
scatters it to its compact rows through the `ids_src1` map (`quantize_scatter_mmq_q8_1_cuda`,
mmq.cu:233-234). Both arms pad the activation's inner dim to a row multiple
(`ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING)`, mmq.cu:120), which sizes the `src1_q8_1` buffer
(mmq.cu:136-138, 205-207); the `s12`/`s13` strides and the `ntx`/`nty` grid are computed from
`ne10_padded`, not `ne10`.

## 2. Block / warp / tile geometry

| Param | Value | Source |
|---|---|---|
| threads/block | 256 (8 warps) | config nthreads=256; mmq-config-ampere.cuh:172 |
| warp size | 32 | mmq.cuh:969 |
| block od tile (I) | 128 | mmq-config-ampere.cuh:172 |
| block token tile (J) | 128 | mmq-config-ampere.cuh:172 |
| rows_per_warp | 32 (J=128 → `J>=48 && J%16==0` → 32) | mmq.cuh:180-186 |
| ntx (x-minitiles/warp) | `rows_per_warp / tile_C::I` = 32/16 = **2** | mmq-vec-dot.cuh:377 |
| accumulator regs | `sum[J*I/(nwarps*warp_size)]` = 128·128/256 = **sum[64]** | mmq.cuh:903 |
| mma per vec_dot (32-k chunk) | j0:8 × k01:4 (step `QI8_1=8`) × ntx:2 = **64 mma.m16n8k32** (16 per k01 sub-iter) | mmq-vec-dot.cuh:414-440 |

Warp-to-tile mapping (mmq-vec-dot.cuh:389-390): the 8 warps split into 4 od-groups by
`i0 = (threadIdx.y/ntx)*rows_per_warp = (ty/2)*32`. Within each od-group, the two warps
de-interleave the token stream via `y += (ty%ntx)*(tile_C::J*MMQ_TILE_Y_K)` (mmq-vec-dot.cuh:379).
Each od-group covers `rows_per_warp=32` od-rows (`ntx=2` × `tile_C::I=16` minitiles) and the full
`J=128` token tile, but **each warp covers only 64 token columns**. A warp does
`J/(ntx·tile_C::J) = 128/(2·8) = 8` j0-steps of `tile_C::J=8` token columns, and the pair jointly
covers all 128. Each j0-step × k01-step × n issues one `tile_C::ne = 16·8/32 = 4`-register C fragment
per minitile (mma.cuh:227), so the 64 `mma` instances per 32-k chunk (per `vec_dot` call) fill the
64 `sum` registers, each accumulated 4× (once per k01 sub-iteration).

**tile_C / fragment mapping.** The mma wrapper is `mma(D, A, B)`, with `tile<16,8,int>` D (C), A,
and `tile<8,8,int>` B (mmq-vec-dot.cuh:370-372). It expands to
`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (mma.cuh:946). Each `int` holds four int8
(K=32 packed into K/4=8 words), so `tile<16,8,int>::ne = 16·8/32 = 4` registers per thread
(mma.cuh:227). This confirms the CAMPAIGN'S "I·J/32 = 4 regs per m16n8k32 C" reading
(`tile<I,J,T,DATA_LAYOUT_I_MAJOR>`: `ne = I*J/32` on the NVIDIA Turing+ branch, mma.cuh:226-227).
The `I·J/64 = 2` figure belongs to the AMD MFMA branch (`#if defined(AMD_MFMA_AVAILABLE)`,
mma.cuh:107-108) and was corrected in r11.

**Lane-level C-fragment map (NVIDIA `tile<16,8,int>`, `DATA_LAYOUT_I_MAJOR`).** For the C (sum)
fragment, each lane holds `ne = 4` values mapped by `get_i(l) = (l/2)*8 + threadIdx.x/4` and
`get_j(l) = (threadIdx.x%4)*2 + (l%2)`. (The audit pointed to mmq-vec-dot.cuh, but the helpers
live in mma.cuh; see mma.cuh:245,262.) A lane therefore owns a 2×2 block of the
16×8 C tile at rows `{threadIdx.x/4, threadIdx.x/4+8}` and columns `{(threadIdx.x%4)*2,
(threadIdx.x%4)*2+1}`: `l=0,1` sit on row `tid/4` (cols `(tid%4)*2` and `+1`), `l=2,3` on row
`tid/4+8`. Because `tile_C::J=8`, these per-lane columns are the token columns the mma writes, and
the `get_j` map is what ties the C fragment's columns to the j0-stepped token tile.

## 3. Activation pipeline

The activation (src1, f32) is quantized to `block_q8_1_mmq` **once per GEMM launch, before the
kernel**, not per block. In `ggml_cuda_mul_mat_q` (mmq.cu:85-256), a vmem pool buffer `src1_q8_1`
is allocated (mmq.cu:138) and filled by a **separate quantize kernel**: `quantize_mmq_q8_1`
(quantize.cu:458), launched via `quantize_mmq_q8_1_cuda` (quantize.cu:575) inside
`ggml_cuda_mul_mat_q` (mmq.cu:156-157 non-MoE, :236-237 MoE; `quantize_scatter_mmq_q8_1_cuda` for the
MoE `dedup_bcast` arm, :233-234). `tile_y` is then bulk-loaded from it (mmq.cuh:909-939). So llama
does **not** fuse the activation quantize into the MMQ kernel; it runs a per-GEMM q8_1 quantize pass
as a separate kernel, once per launch rather than per block in the hot loop. The minfer asymmetry
still stands: llama quantizes the activations **once per GEMM call**, while minfer's default path
pays its own r23 "convert f32→f16" 73 ms per-launch tax. The costs are of the same order, so
**minfer's r23 default-path accounting should credit llama with a quantize-pass cost similar to its
own convert tax.** The q8_1 quantize is cheaper than minfer's f32→f16 convert, but "llama pays
zero" is not correct.

`block_q8_1_mmq` (mmq.cuh:27-46) is a 128-element block (QK8_1_MMQ = 4·QK8_1 = 128): a leading
16-byte union of scales (`d4[4]`, `ds4[4]`, or `d2s6[8]`) plus `int8_t qs[128]`, with
`sizeof == 144 B` (mmq.cuh:56-57). The layout comment (mmq.cuh:28-36) says the y data is grouped
into 128-value blocks and transposed, and **each block is padded with 16 bytes, with the pad reused
for the block scale and partial sum**. That is the "d/ssum in pad bytes" claim. For Q4_K/Q5_K the
DS4 layout applies (mmq.cuh:82-84): `half2 ds4[4]` carries one 16-bit scale + one 16-bit partial
sum per 32 values (d0,s0,d1,s1,…).

Inside the kernel, the activation tile `tile_y` has row stride `MMQ_TILE_Y_K = 36 ints = 144 B`
(mmq.cuh:119; `MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI8_1 = 32 + 4`, since `QI8_1 = QK8_1/(4·QR8_1) = 32/4 = 8`,
ggml-common.h:124,258). The row is `[scale || qs]`: the q8_1 scale union (`half2 ds4[4]` in the DS4
layout used for Q4_K/Q5_K, i.e. 4 ints) is read at `(half2*)y`, and the 32-int qs plane at `y+4`
(mmq-vec-dot.cuh:383-384). The smem row stride therefore **equals** the global `block_q8_1_mmq` size
(144 B, mmq.cuh:56-57). The two looked "different" earlier only because the scale word was
miscounted as 1 int instead of the DS4 layout's 4 ints.

## 4. Weight staging & smem layout

`load_tiles_q4_K` (mmq-load-tiles.cuh:703-812) stages the raw q4_K weight into `tile_x` in the MMA
data layout. Per 256-k super-block, each row of the weight is 144 B raw (block_q4_K = d[2] +
dmin[2] + scales[12] + qs[128]). In smem the weight stays **raw nibbles, one per byte (0..15), not
expanded to signed int8**:

```
x_qs[i*sram_stride + 16*(txi/8) + txi%8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;   // mmq-load-tiles.cuh:736
x_qs[i*sram_stride + 16*(txi/8) + txi%8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;   // mmq-load-tiles.cuh:737
```

The `0x0F0F0F0F` mask isolates each 4-bit nibble into its own byte. **There is no `__vsubss4`
centering and no dmin subtraction at this point.** The dmin is instead folded into the scale:
`x_dm[i*sram_stride
+ 4*ksc + l] = (bxi->dm * make_half2(1.0f,-1.0f)) * make_half2(sc8[l], m8[l])`
(mmq-load-tiles.cuh:772-777), so the half2 holds `(d·sc, −dmin·m)` per 32-value sub-block.

The smem row stride is `sram_stride = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1)
= 2·MMQ_TILE_NE_K + 2·MMQ_TILE_NE_K/QI8_1 + 4 = 64 + 8 + 4 = **76 ints (304 B)**` (mmq.cuh:137).
The second term is `2·MMQ_TILE_NE_K/QI8_1 = (2·32)/8 = 8`, not 2; the earlier "70 ints (280 B)"
undercounted it. `K%8 == 4` is statically enforced (mmq.cuh:153-159). The "+4" is the 16-byte pad
that makes consecutive rows rotate bank phases. The nibble plane occupies the leading
`2·MMQ_TILE_NE_K = 64` ints, and the half2 scale plane follows at offset 64 (mmq-vec-dot.cuh:381-382).

**Barrier structure.** Per `MMQ_ITER_K = 256` k-iteration, `mul_mat_q_process_tile`
(mmq.cuh:907-940) runs `load_tiles(weight) + stage y-half-1 → barrier → vec_dot(k00=0) → barrier →
stage y-half-2 → barrier → vec_dot(k00=32) → barrier` = **4 barriers per 256 k = 2 per 128 k**,
identical to minfer at `MMQ_KD=8` (256-k). That is what the r20 "barrier density at parity"
finding verified (structurally established from the source, r20).

**Synchronous staging, no cp.async.** The weight and activation tiles are staged with plain
`global→(register)→smem` stores (mmq.cuh:907-939), ordered by `__syncthreads`. The classic
(non-Blackwell-fp4) MMQ path has **no cp.async / TMA pipeline**; latency hiding comes solely from
having enough resident warps, not from prefetch depth.

**Q6_K specialization — different scale layout from q4_K.** Q6_K uses `GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K`
with its own load (`ggml_cuda_mmq_load_tiles_q6_K`, mmq-load-tiles.cuh:938) and vec_dot
(`ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma`, mmq-vec-dot.cuh:1018), and no raw-nibble dmin fold. Its smem
row stride is `2·MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K + MMQ_TILE_NE_K/8 + 7 = 64 + 1 + 4 + 7 = 76 ints`
(mmq.cuh:143; `QI6_K = QK_K/(4·QR6_K) = 256/8 = 32`, ggml-common.h:139). The q6_K nibbles are **fully
centered at load**: `x_qs[...] = __vsubss4(ql | qh, 0x20202020)` (mmq-load-tiles.cuh:982-983)
subtracts 32 from each byte, producing signed int8 in [−32,31], so no dmin term is needed later.
By contrast, q4_K keeps raw 0..15 nibbles and removes dmin at accumulate. The scale layout is split
rather than a half2: one `float d` per row
(`x_df[i*(MMQ_TILE_NE_K/QI6_K) + i/QI6_K] = bxi->d`, mmq-load-tiles.cuh:1003), plus an `int8` scale
per 16-value sub-block (`x_sc`, mmq-load-tiles.cuh:1021; unpacked per byte at
mmq-vec-dot.cuh:1115-1121). The rescale is therefore two-stage: `tmp = (C0·scA0 + C1·scA1)·dB` is
accumulated per j0-step, then `sum += tmp·dA` (mmq-vec-dot.cuh:1161,1170). The signed int8 scale is
thus folded with the float `d` at the end, a materially different flow from q4_K's `sum += dmA·dsB·C`.

## 5. Launch schedule

The host launch is `launch_mul_mat_q` (mmq.cuh:1393-1473). It reads `nsm` (mmq.cuh:1397) and
chooses between an xy-tiled grid and the stream-k grid:

```
const int ntiles_dst = ntx*nty*ntzw;                            // mmq.cuh:1439
const int tiles_nwaves = (ntiles_dst + nsm - 1)/nsm;            // mmq.cuh:1440
const int tiles_efficiency_percent = 100*ntiles_dst/(nsm*tiles_nwaves);  // mmq.cuh:1441
block_nums_stream_k = (NVIDIA && efficiency >= 90) ? ntiles_dst : nsm;    // mmq.cuh:1442
```

**ntx/nty derivation.** The grid dims are host-derived from the tile sizes, not hardcoded:
`nty = (nrows_x + I - 1)/I` and `ntx = (ncols_max + J - 1)/J` (mmq.cuh:1410-1411); the kernel
recomputes `nty = (nrows_x + I - 1)/I` from the passed `nrows_x` (mmq.cuh:974) and receives `ntx`
as a fast-divisor param (`ntx_fd`, mmq.cuh:1421). This parameterization drives the stream-k
`ntiles_dst = ntx·nty·ntzw` (mmq.cuh:1439) and the fixup `ntiles_dst % blocks != 0` decision
below, so `ntx`/`nty` are dictated by `ncols_max`/`nrows_x` (the ubatch shape), not by a dispatch
threshold.

For the nt-512 q-proj (`ntx=4, nty=28`): `ntiles_dst = 112`, `tiles_nwaves = ceil(112/48) = 3`,
`efficiency = 100·112/144 = 77.8% < 90%` → `block_nums_stream_k = nsm = 48` → **grid (48,1,1)
persistent blocks**, plus the fixup kernel because 112 % 48 ≠ 0 (`fixup_needed` mmq.cuh:1446).

**Why the fixup exists.** Stream-k splits the K-range (`blocks_per_ne00` super-block count) across
the 48 blocks (mmq.cuh:1066-1074), so a block may work on the **tail of one output tile and the head
of another**. Two blocks can then contribute to the same output tile non-deterministically, and
because the accumulation is fp, the order of partial-sum adds is not reproducible.
`mul_mat_q_stream_k_fixup` (mmq.cuh:1239-1375) runs as a second launch (grid (48,4,1),
mmq.cuh:1454). It reads the `tmp_last_tile` partials written by the `fixup=true` last iterator
(mmq.cuh:1232-1236) and combines them into `dst`. This is the numeric cost of stream-k: the
campaign measured the fixup at **+34 μs** (r20).

**Write-back epilogue.** The accumulator is fp32 end-to-end. The C fragment is an int32 mma result,
but the rescale `sum += dmA.x·dsB.x·C.x + dmA.y·dsB.y` (mmq-vec-dot.cuh:434-437) converts it, and
`sum[]` is `float` (mmq.cuh:903). So `write_back` is a **plain per-value global store**,
`dst[ids_dst[j]*stride + i] = sum[(j0/tile_C::J + n)*tile_C::ne + l]`
(`ggml_cuda_mmq_write_back_mma`, mmq.cuh:473-525, esp. :519; no NVFP4/y_scale rescale on the
Q4_K path). For stream-k the `fixup=true` arm writes **contiguous per-block** partials instead:
`write_back(sum, ids_dst, tmp_fixup + blockIdx.x*(J*I), y_scale, I, I, J)` (mmq.cuh:943). The
separate `mul_mat_q_stream_k_fixup` second launch runs **only** when `ntiles_dst % block_nums_stream_k.x
!= 0` (`fixup_needed`, mmq.cuh:1446; allocated tmp_fixup :1450-1451, fixup launch :1464-1469).

**Occupancy math.** `nbytes_shared = nbs_ids + nbs_x + GGML_PAD(nbs_y, nthreads·sizeof(int))`
(mmq.cuh:1386-1391), with `nbs_ids = J·4 = 512`, `nbs_x = I·sram_stride·4 = 128·76·4 = 38,912`,
and `nbs_y = J·144 = 18,432`. At the profiled I=J=128 shape, `GGML_PAD(18,432, 1024) = 18,432`
(18,432 = 18×1024, so **no pad step**; the pad only applies when J is not a multiple of 64, e.g.
J=80). The total is **57,856 B ≈ 56.5 KB** per block. With ~99 KB shared/SM on GB10, that is
1 block/SM, and `__launch_bounds__(nthreads, 1)` (mmq.cuh:953) pins it there. 8 warps over 4
schedulers gives **2.00 active warps/sched**, matching the r20 capture. The occupancy lever that
raw-nibble smem buys is real for **smaller J tiles** (e.g. J=64 → `nbs_y = 9,216`, total 48,384 B
≈ 47.3 KB → 2 blocks/SM). At the profiled I=J=128 shape, llama is 1 block/SM exactly like minfer.

## 6. Compute loop & numerics

The q4_K compute loop uses the **universal `ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma`** (dispatched at
mmq.cuh:770), with the weight dequantized once in `load_tiles_q4_K`. Core (mmq-vec-dot.cuh:369-442):

- **Loop granularity (NVIDIA path).** `vec_dot` is called once per 32-k chunk (per `k00`), and each
  call issues **64 `mma`**: `j0` = {0,16,…,112} (8 steps, stride `ntx·tile_C::J = 16`) × `k01` =
  {0,8,16,24} (4 steps, step `QI8_1=8`) × `n` = {0,1} (2) (mmq-vec-dot.cuh:414-440). There are
  **8** A-frags (`tile_A
  A[ntx][MMQ_TILE_NE_K/QI8_1]` = A[2][4], mmq-vec-dot.cuh:386, loaded once before the j0 loop) and
  **32** B-frags (`tile_B`, one per j0×k01, :420, reused across the 2 n-iterations). Because
  the `sum` index does not depend on `k01`, each `sum` slot is accumulated **4×** per vec_dot (once
  per k01 sub-iteration). (The campaign's "16 mma per 32-k chunk" is the per-k01 count, 8 j0 × 2 n.)
- A-fragments `tile_A[ntx]` are loaded by `load_ldmatrix(A[n], x_qs + (i0+n·tile_A::I)·sram_stride + k0,
  sram_stride)` (mmq-vec-dot.cuh:397), an ldmatrix.m8n8.x4 over the raw-nibble rows.
- B-fragments `tile_B` are loaded by `load_generic(B, y_qs + j0·MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K)`
  (mmq-vec-dot.cuh:420), a plain LDS (the source comment: "**faster than load_ldmatrix**").
- `mma(C, A[n][k01/QI8_1], B)` → `mma.m16n8k32.row.col.s32.s8.s8.s32`, with **int32 accumulate**
  (mma.cuh:946; C/D are int-only, and ptxas rejects the f32-accumulate spelling, r15).
- **Per-chunk rescale.** For each C value (mmq-vec-dot.cuh:434-437):
  `sum[i] += dmA.x·dsB.x·C.x + dmA.y·dsB.y`, where `dmA = __half22float2(x_dm[...])` and
  `dsB = __half22float2(y_dm[...])` (mmq-vec-dot.cuh:426,408). Here `dmA.x` is the weight scale
  `d·sc`, `dmA.y` is `−dmin·m`, `dsB.x` is the activation scale `d`, and `dsB.y` is the activation
  partial sum `ssum`. The dmin correction is therefore a **rank-1 fold in (token, od-col)** applied
  at accumulate time, exactly the term the campaign's r15 `dma = da·(float)sa` fold mirrors.

**`get_scale_min_k4` semantics** (ggml-quants.c:880-887): the function decodes the packed 12-byte
`scales` array of a q4_K/q5_K super-block into per-32-value `(d_scale, dmin)` pairs. For `j < 4`:
`d = scales[j] & 63, m = scales[j+4] & 63`; otherwise `d = (scales[j+4]&0xF) | ((scales[j-4]>>6)<<4)`,
`m = (scales[j+4]>>4) | ((scales[j]>>6)<<4)`. These are six 6-bit and six 4-bit-composed codes. The
kernel does not call it directly; the mma path's `load_tiles_q4_K` applies the equivalent unpack
via `unpack_scales_q45_K` (mmq-load-tiles.cuh:766-767). The semantics are: each 256-value
super-block has 8 sub-blocks, each with its own `(scale, dmin)`, and a value `v ∈ [0,15]`
dequantizes to `d·s·v − dmin·m`.

**Where "dequant-at-use" happens.** The weight nibbles are raw in smem (0..15); they are **not**
signed-centered and not expanded at staging. The mma consumes them as the int8 operand, so the
accumulator holds `Σ nibble·act` with values in the unsigned range. The centering (dmin) offset is
removed by the `dmA.y·dsB.y` term in the fp rescale. llama's "dequant" is therefore split: nibble
isolation at load (0x0F mask), dmin removal at accumulate. minfer, in contrast, byte-expands the
nibbles to per-k int8 during staging (`qb8`) and folds dmin into a `float2 (d, dmin·m)` scale.

**Rescale precision.** At the CUDA level the rescale is **fp32** (the `float2` from `__half22float2`
multiplied and accumulated in fp32, mmq-vec-dot.cuh:434-437). See §Corrections for the tension
between this source-level reading and the r25 census attribution.

## 7. Measured profile (r20 + r25, matched nt-512 q-proj)

Both captures are on the **same matched layer-0 q-proj GEMM** (nt=512, id=od=3584).
`mul_mat_q<12,128,0>` runs grid (48,1,1) + fixup (grid 48,4,1). minfer `mmq_raw_wide_nt_kernel<..>`
grid (4,28) = 112 short blocks, 2.33 waves.

**r20 stall table** (per-issue-active warp ratio; llama = launch 0 of 8, identical at launch 6):

| metric | minfer `<4>` | minfer `<8>` | llama.cpp `<12,128>` |
|---|---:|---:|---:|
| duration q-proj (μs) | 632.4 | 609.6 | 263.6 |
| issue /cyc/sched | 0.16–0.26 | 0.20 | **0.42** |
| eligible /cyc | 0.22–0.28 | 0.28 | 0.64 |
| warps active /cyc | 2.00 | 2.00 | 2.00 |
| warp inst / tile (k) | 499 | 488 | 356 |
| IMMA mma-inst | 1,605,632 | 1,605,632 | 1,605,632 |
| long_scoreboard | **6.22** | 5.76 | **1.15** |
| wait | 0.63 | 0.57 | 0.58 |
| barrier | 0.26 | 0.17 | 0.19 |
| short_scoreboard | 0.34 | 0.53 | 0.12 |
| not_selected | 0.41 | 0.40 | 0.50 |
| math_pipe_throttle | 0.36 | 0.34 | 0.47 |
| mio_throttle | 0.11 | 0.28 | 0.25 |
| lg_throttle | 0.33 | 0.60 | 0.09 |
| dispatch_stall | 0.29 | 0.28 | 0.31 |
| LDS bank conflicts | 3,211,264 | 3,211,264 | **42** |

r20 readings that survive: **issue efficiency (0.42 vs 0.26) at equal occupancy (2.00 warps/sched)
is the carrier. The stall gap is long_scoreboard (6.22 vs 1.15, 97% of the named excess: minfer
warps spend ~86% of resident cycles on global-load latency, llama ~24%). The r13 stall table was
double-distorted (pre-r14 kernel at nt-2630 vs llama nt-512). IMMA is EXACTLY at parity
(1,605,632 = mma.m16n8k32 count for the same GEMM).** Launch shape (stream-k vs 3-wave), occupancy,
tensor work and memory bytes are ruled out, and the fixup costs +34 μs.

**r25 SASS opcode-class census** (per 128×128 output tile, fully reduced over K=id; `pred_on` /
32 → warp, validated to ~1.4% of `smsp__inst_executed.sum`):

| SASS class (ncu opcode metric) | ours/tile | theirs/tile | delta/tile | ratio | verdict |
|---|---:|---:|---:|---:|---|
| integer ALU (IADD3/IMAD/LEA/SHF/SEL/ISETP/LOP3) | **113,552** | 44,087 | **+69,465** | 2.58× | ← 77% of surplus |
| FP32 FMUL (rescale) | 72,592 | 57,344 | +15,248 | 1.27× | dequant-rescale |
| conversion (I2FP/F2I) | 72,600 | 58,254 | +14,346 | 1.25× | int-mma→fp32 |
| misc (NOP/CS2R) | 13,336 | 5,851 | +7,485 | 2.28× | loop/init |
| control-flow (BRA/isync) | 3,584 | 1,160 | +2,424 | 3.09× | loop control |
| uniform datapath (UR) | 1,808 | 55 | +1,753 | 33× | uniform regs |
| FP32 FFMA (rescale/accum) | 114,688 | 114,688 | +0 | 1.00× | **identical** |
| bit (LOP3/PRMT/SHF) | 8 | 456 | −448 | 0.02× | (theirs more) |
| fp16 HADD2/HFMA path | 15,232 | 36,400 | −21,168 | 0.42× | (theirs more) |
| memory (LDG/STS/LDS/LDSM) | 31,816 | 36,836 | −5,020 | 0.86× | (theirs more) |

Totals reconcile: ours `smsp__inst_executed.sum` = 49,900,928 → **445,544 warp-inst/tile**; theirs
39,844,864 → **355,758**; **surplus +89,786/tile (25.2%)**. Dedicated warp-family memory metrics
(per tile): global_ld ours 6,944 / theirs 6,384; LDSM ours 8,064 / theirs 1,792 (+6,272, 4.5×);
shared_ld ours 8,960 / theirs 19,346 (2.2× more); shared_st ours 5,376 / theirs 7,730.

**r20/r23 duration.** The matched nt-512 q-proj GEMM costs **263.6 μs (llama) + ~34 μs fixup**; the
per-tile wall is 113 μs (llama) vs 211 μs (minfer). The r23 cross-model figure for the full prefill
GEMM class is **llama MMQ 39.5 μs/GMAC** (incl. fixup), against minfer's default f16 path at
59.5 μs/GMAC + 73 ms convert tax. LDS bank conflicts: llama ~42 vs minfer 3.2M (r20) / 16.86M op_ld
+ 6.47M op_st (r22, before the XOR swizzle zeroed op_ld).

## 8. Why it is fast — the design's logic

The campaign's cross-cutting conclusion (r13, r15, r20, r22, r25) is that llama's MMQ wins on two
coupled axes. The census (r25) shows the winning mechanism is **not** the mma or the memory path
(both at parity or better) but the *support instruction stream* and the *occupancy that the smem
budget buys*:

1. **Raw-nibble weight plane halves the smem budget.** `mmq-load-tiles.cuh` keeps the weight as 4-bit nibbles
   (one per byte, `0x0F` mask) in the 70-int stride, while the expanded-byte form (minfer's `qb8` int8
   per-k) is ~2× the bytes. At a smaller J this is the difference between 1 and 2 blocks/SM, i.e.
   between ~2 and ~4 warps/scheduler of latency coverage. The tradeoff: the mma consumes raw 0..15
   nibbles (the accumulator carries the unsigned dot), and dmin centering is deferred to a rank-1 fp
   rescale term.
2. **q8_1 pre-quantization of activations, once per GEMM.** The Q8_1 SRAM layout carries the
   per-32 scale **and** the partial sum in the 16-B pad word, so the activation operand needs no
   in-loop dequant; `dsB.y` (the partial sum) is available for free.
3. **The fp16 scale path keeps the rescale op count low** (per r25 attribution). The dequant-rescale
   runs through 16-bit half2 scale values rather than a full fp32 I2F → FP32 FMUL chain, so the
   per-chunk `sum += dmA·dsB·C + dmA.y·dsB.y` takes few instructions. minfer's fp32 rescale pays more
   FMUL + I2FP (72,592 + 72,600 vs 57,344 + 58,254).
4. **Tight index math and no redundant work per MAC.** The 32-od-row × 64-token warp shape (the two
   warps of an od-group jointly cover the full 128 tokens; see §2) halves the A-fragment loads per
   MAC against a 16-row warp (r13: "their warp covers 2× the od-rows"), and the B-fragment is loaded
   once per (warp, j0-step) via plain LDS. minfer's r17 remap tested this warp shape and measured it
   NEUTRAL at 1 block/SM (see §10 Direction C).
5. **The mma work itself is at hard parity.** IMMA and FFMA are byte-identical between the engines
   (r20: 1,605,632; r25: FFMA 114,688/tile both, IMMA 2×MAC both). Compute is never the gap.

**The tradeoffs it accepts:** (a) the nibble is expanded and dequantized at use inside the
accumulate (a per-32-k rescale term rather than a fully pre-centering staging); (b) the stream-k
schedule requires a **separate fixup pass** (+34 μs) to reorder fp partial sums; (c) the tile is
**coupled to the ubatch shape**, because `J=128` is chosen to minimize `ntx` for the 512-token
ubatch and `mul_mat_q_switch_J` picks the largest `J` that fits `ntiles_x` (mmq.cuh:1484-1500).

> **Scope note (2026-12-09):** §9 and §10 below contrast llama.cpp with minfer's **raw K-quant** kernel
> (`mmq_raw_wide_nt_kernel`, the q4_K path of r13–r25). They do **not** describe the Q8_0 weight kernel
> (`mmq_nt_kernel`) that the prefill campaign has been chasing since #871 — that kernel's structure, its
> 4.22× sector gap and the falsified bottleneck models are in
> [CUDA-PREFILL-GEMM-CAMPAIGN.md](./CUDA-PREFILL-GEMM-CAMPAIGN.md), whose §4.8 is the Q8_0 contrast.
> The r13–r25 lever list in §10 (raw-nibble B, half2 rescale, warp shape) applies to the raw kernel only.

## The q8_0 MMQ launch schedule on Blackwell: stream-K

Measured on `ca3d5a3e1` at our cell (records
[158](./cuda_optimization_steps/158-llama-inner-loop-counters.md),
[159](./cuda_optimization_steps/159-llama-memory-profile.md)): for q8_0 the ampere config table applies
(`mmq-config-ampere.cuh`, `I = 128`, `J = 128`, `K_vram = 256`, `nthreads = 256`, `occupancy = 1`,
**`stream_k = true`**). The kernel is `mul_mat_q<8, 128, 0>` with a **48-block grid, one block per
SM**, followed after every matmul by `mul_mat_q_stream_k_fixup<8, 128, 0>` (grid 48×4, 128 threads).
Staging is synchronous (no `cp.async` in `mmq*`), `get_int_b2` reads two `u16` per word, activations
are `block_q8_1` (36 B), weights stay in the raw 34-byte blocks, and `ldmatrix` is used.

Per-class counters (pp2048, same session): `attn_q` 20.6 M instructions / 4.85 M sectors (instr/sector 4.25) /
552 276 cycles; `ffn_down` 28.9 M / 7.27 M. Against minfer's padded-plane panel kernel that is 1.21× / 1.51× /
1.49× — with **half** the load requests and **2.02×** the L2 read sectors on our side.

## 9. Contrast with minfer's MMQ (the raw K-quant kernel — see the scope note above)

The campaign's kernel is `mmq_raw_wide_nt_kernel<KDR>` (mmq_raw.cu:224):
block 128 od × 128 tokens, warp = 16 od-rows × full 128-token tile, 8 A-frags + 2 B-frags = 16
chains, `sum[64]`. Its staging layout (mmq_raw.cu:224):

| operand | minfer wide (r22/r25 HEAD) | llama MMQ |
|---|---|---|
| activation | `qa8` 32-B chunks, **XOR-swizzled** granules, d/ssum in `sda_q` | Q8_1 SRAM, scale+partial in the 16-B pad |
| weight | `qb8` **expanded per-k int8** (nibbles 0..15, one per byte), slot-major 48-B stride | **raw nibbles** (0x0F mask), 70-int stride |
| scale | `sds` **float2** (d, dmin·m) — **fp32 rescale** | half2 (d·sc, −dmin·m) — fp16-op code path |
| staging | **single-buffer synchronous**, split-phase (r20) | synchronous, 4 barriers/256-k |

**The design differences and their measured consequences:**

- **Expanded B (qb8) + fp32 rescale.** At KD=8, minfer's smem budget is **98,304 B → 1 block/SM**,
  against llama's 56.5 KB (1 block/SM at I=J=128, but with the headroom to reach 2 at smaller J).
  The r25 census attributes minfer's +89,786 surplus to **integer ALU +69,465 (77%)** (address and
  predicate math for the 8-A-frag LDSM plus staging bounds) and **fp32 dequant-rescale +29,594**
  (FMUL+I2FP).
- **Measured efficiency.** minfer issues **0.25–0.26** vs llama **0.42** (r13/r20/r25; r15 noted a
  sub-1:1 instruction→duration tracking at stall-bound SM% ≈ 31), and llama eligible is 0.64 vs
  minfer 0.28. minfer's long_scoreboard fell from 6.22 (pre-r20) to 2.92 (post-split-phase), but
  the freed stalls re-saturated on lg_throttle 0.33→2.38 (r20). The remaining occupancy-bound
  **residual ≈ 1.4×** (minfer 211 μs/tile vs llama 113 μs/tile + 34 μs fixup).

**The quadruple-confirmed paradigm verdict (r20, r21–r22, r24, r25).** Four independent lever
families all hit the same wall:

- (r20) the gap carrier is long-scoreboard/latency, not barriers or bytes;
- (r21/r22) the staging is **instruction/issue-bound**: coalesced staging and swizzle change
  sector/LDSM-conflict counts but move wall >0, and any "saving" that adds ALU loses;
- (r24) tile-order swizzle and persistent blocks are regressive, so the scheduling structure family
  is closed;
- (r25) a **−38% integer-ALU cut** (kd `#pragma unroll`) halves the instruction surplus but moves
  the wall by **<0.5%**, so the kernel is **issue/occupancy-bound, not instruction-count-bound**.

The binding resource is "more resident warps per SM", i.e. 2 blocks/SM, i.e. the smem budget.
llama's 86% (r23) memory-throughput GEMM illustrates the other half: the raw-byte B-stream
(4.5 bit/weight) at high SOL beats an f16 16-bit stream by ~1.5×/MAC.

## 10. Implications for a redesign (raw K-quant kernel — see the scope note at §9)

The campaign's lever map (each family measured-closed in r13–r25) leaves exactly three untried
levers, all on the *occupancy* and *instruction-width* axes rather than the memory/scheduling
axes:

- **Direction A — raw-nibble B in smem to halve the smem budget → 2 blocks/SM (the occupancy lever
  no measured family touched).** Remove the weight nibble expansion from staging (`qb8`) and keep
  the raw 4-bit plane (0x0F mask), so the B tile costs ~half the bytes. This is the
  one lever that directly attacks `1 block/SM → 2.00 warps/sched` (the r25 "occupancy/latency-hiding"
  conclusion) without adding instructions. It requires the mma to consume unsigned nibbles with a
  rank-1 dmin fold: arithmetic identical to llama's, parity-safe, with no add-reordering.
- **Direction B — fp16 half2 rescale (numerics gated).** Shift the dequant-rescale from fp32
  (FMUL+I2FP, minfer's +29.6k/tile) to the half2 path, cutting the largest remaining fp surplus.
  This is gated on numerics: the parity gate is 1e-3, and minfer's fp32 rescale is what the campaign
  kept for exactness. The r15 "f32-accumulate mma does not exist" result also caps how far this can
  go.
- **Direction C — revisit the 2×-od-row warp shape after A.** The warp is currently 16 od-rows;
  llama's 32-od-row shape (2 minitiles) halves the A-fragment load work per MAC. This was measured
  NEUTRAL in r17 at 1 block/SM (instructions −5.8%, wall ~0), so it is only meaningful once A (2
  blocks/SM) has changed the latency regime.

**Risks and gates to respect with any of these:** (1) **parity**: the q4_K dmin fold and the
`0x0F` mask must reproduce `get_scale_min_k4` semantics bit-identically under the 1e-3 tolerance;
(2) **token identity**: any fp add-reordering (e.g. a stream-k k-split) breaks the greedy
token-identity gate, which is harder than the 1e-3 numeric gate (r24 rung-3 decision);
(3) **smem-cap guard**: the launcher must re-derive smem and refuse KD=8 if it exceeds the device
cap (the silent-attr-failure regression of the r7-era wide tile); (4) the **op_st conflict mass**
(6.47M, r22) remains the store-side residual and would need re-tiling if a future shape change
touches the B staging stores.

---

## Corrections & source-level nuances

The following items are places where the campaign document's claims differ from, or are not fully
reconciled with, the source at `ca3d5a3e1`. The empirical core (r20 stall table, r25 census) is
unchanged; these are precision notes.

The numbered items fold in the post-r25 source audit. Items marked **(resolved)** supersede the
corresponding claim. The r13/r25 historical notes are kept but flagged where the audit corrects
them.

1. **"65-int padded stride" ≠ source.** `CUDA_OPTIMIZATION.md` r13 describes llama's weight plane as
   "raw-nibble (65-int padded stride, bank-rotating)". The source's `sram_stride` for the Q4_K
   (Q8_1) layout is **76 ints (304 B)**: `2·32 + 2·32/8 + 4` (mmq.cuh:137), with `K%8==4` enforced
   (mmq.cuh:153-159). The "16 B pad" half matches (the `+4` ints), but the "65-int" figure was not
   reproduced, so treat the verified stride as 76. *(resolved — the audit confirmed the stride but
   carried the earlier "70 ints" slip; the `2·32/QI8_1` term is 8, so the stride is 76.)*
2. **"fp16 dequant-rescale" vs source-level fp32.** `CUDA_OPTIMIZATION.md` r25 attributes llama's
   throughput advantage to "llama dequantizes to **fp16** (HADD2/HFMA path)". At the CUDA level the
   `q8_1×q8_1_mma` rescale is **fp32**: `sum += dmA.x·dsB.x·C.x + dmA.y·dsB.y`, with `dmA`/`dsB` as
   `float2` produced by `__half22float2` (mmq-vec-dot.cuh:426,434-437). The half2 is the *storage*
   of the scale; the arithmetic is fp32. The census's high llama fp16 opcode count (36,400) is
   therefore empirical, but its origin is not fully resolved from the source; the half2 scale
   construction in `load_tiles_q4_K`, mmq-load-tiles.cuh:772-777, is the most likely contributor.
   The campaign's "fp16 rescale" wording is an interpretation, not a source-verified arithmetic
   description. The *direction* of the binary advantage for llama (fewer fp32 FMUL/I2FP, more fp16
   ALU) is real and is what the census records. *(still interpreted, not source-verified.)*
3. **`MMQ_TILE_Y_K` = 36 ints = 144 B (resolved).** The doc and `CUDA_OPTIMIZATION.md` quoted **33 ints
   / 132 B** (`MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI8_1 = 32+1`). The Q8_1 DS4 scale word is **4 ints**
   (`half2 ds4[4]`), not 1, so `MMQ_TILE_Y_K = 32 + 32/QI8_1 = 32 + 4 = 36` ints = **144 B**
   (mmq.cuh:119; `QI8_1 = QK8_1/(4·QR8_1) = 32/4 = 8`, ggml-common.h:124,258). The smem row stride
   therefore **equals** the global `block_q8_1_mmq` size (144 B, mmq.cuh:56-57). The earlier
   "global 144 B ≠ smem-row 132 B" distinction (old item 3) is superseded: the two differed only
   because the scale word was miscounted as 1 int.
4. **"2 blocks/SM → 4 warps/scheduler" as an explanation of the profiled result.** The profiled
   `mul_mat_q<12,128,0>` runs at **1 block/SM** (56.5 KB > 99/2, plus `__launch_bounds__(…, 1)`),
   exactly like minfer. The 2-blocks/SM benefit is the design's occupancy *lever* that materializes
   at smaller J tiles; do not read it as the measured occupancy of the nt-512 q-proj capture.
   (Not verified at any J in this campaign.)
5. **"x_qs" naming.** `CUDA_OPTIMIZATION.md` and this doc use `x` for the weight and `y`/`tile_y`
   for the q8_1 activation (per the mul_mat ordering src0=weight, src1=activation). In
   `block_q8_1_mmq` the int8 data field is `qs`, and in the kernel it is read at `y+4`
   (mmq-vec-dot.cuh:383). Any campaign reference to "x_qs" as *activation* data should be read as
   the weight's nibble plane (`x_qs` inside `load_tiles_*`), not the activation; the activation qs
   is `y_qs`.
6. **Compute-loop granularity (resolved).** Each `vec_dot` call (one 32-k `k00` chunk) issues **64
   `mma`**: `j0` 8 steps × `k01` 4 steps (step `QI8_1=8`) × `n` 2 (mmq-vec-dot.cuh:414-440). The
   campaign's "16 mma per 32-k chunk" is the per-`k01` count (8 `j0` × 2 `n`). A-frags = `A[2][4]`
   = 8, B-frags = 32, and each `sum` slot is accumulated 4× per vec_dot.
7. **"llama pays zero convert tax" ≠ source (resolved).** The activations are quantized by a **separate
   kernel**, `quantize_mmq_q8_1` (quantize.cu:458), launched by `quantize_mmq_q8_1_cuda`
   (quantize.cu:575), inside `ggml_cuda_mul_mat_q` (mmq.cu:156-157 non-MoE, :236-237 MoE). The
   quantize is not fused in-kernel. minfer's r23 default-path accounting should credit llama with a
   quantize-pass cost of **similar order to minfer's convert tax**: the q8_1 quantize is cheaper
   than f32→f16, but "llama pays zero" is wrong.
8. **nbs_y pad (resolved).** `nbytes_shared = nbs_ids + nbs_x + GGML_PAD(nbs_y, nthreads·sizeof(int))`
   (mmq.cuh:1386-1391). At J=128, `GGML_PAD(18,432, 1024) = 18,432` (18,432 = 18×1024), i.e. **no pad
   step** for the profiled shape. The total at this shape is `512 + 128·76·4 + 18,432 = 57,856 B`
   (≈56.5 KB), not the earlier 54,784 B (53.5 KB). The audit kept the total unchanged while fixing
   the pad, but the `nbs_x = I·sram_stride·4` term also rises to 38,912 because `sram_stride` is 76.
   The pad only applies when J is not a multiple of 64.
9. **`tile<16,8,int>::ne` cite (resolved).** `ne = I·J/32 = 4` is on the NVIDIA Turing+ branch at
   **mma.cuh:227**; mma.cuh:108 is the AMD MFMA `I·J/64` branch.
10. **Warp token coverage (resolved).** Each warp covers **64 token columns**, not the full 128:
    `y += (ty%ntx)*(tile_C::J*MMQ_TILE_Y_K)` (mmq-vec-dot.cuh:379) de-interleaves the od-group pair,
    whose two warps jointly cover 128. This is the warp shape minfer's r17 remap tested (measured
    NEUTRAL for minfer).
11. **Dispatch edge (resolved).** The `ne11 < MMQ_DP4A_MAX_BATCH_SIZE` gate (mmq.cu:327) sits **inside
    the NVIDIA-only branch** (`GGML_CUDA_CC_IS_NVIDIA`, mmq.cu:326-328); the AMD/RDNA gates are
    separate (mmq.cu:330-385).
12. **Audit citation notes.** The GAP A lane-map helpers `get_i`/`get_j` for `tile<16,8,int>` live in
    **mma.cuh:245,262**; the audit's mmq-vec-dot.cuh:245,262 pointer is off by file, because the
    helpers are in mma.cuh, which mmq-vec-dot.cuh includes. The GAP E host `ntx` is computed at
    **mmq.cuh:1410-1411** (not :136-158), and the kernel recomputes `nty` at mmq.cuh:974.


## 11. minfer redesign design — direction A (raw-nibble B smem, 2 blocks/SM)

This is the **Phase-1 design** (document only, `src/` untouched) for minfer's next CUDA MMQ GEMM
kernel: the **raw-nibble-smem variant targeting 2 blocks/SM**. It is the one occupancy lever that
no measured family in the r13–r25 campaign touched, per §9–§10. Everything below is derived from
the r-numbered facts in `docs/CUDA_OPTIMIZATION.md` and the llama.cpp source at `ca3d5a3e1`. A
Phase-2 implementer can build the kernel from this section alone, without re-deriving the geometry.

**Headline hypothesis (the bet).** The r25 census verdict is exact: IMMA and FFMA are at **hard
parity** (FFMA 114,688/tile both; IMMA 2×MAC both), the surplus is 100% support instructions
(integer/address ALU +69,465/tile = 77% of the +89,786 surplus), and a **−38% integer-ALU cut moved
wall by <0.5%** (r25). The kernel is therefore **issue/occupancy-bound, not instruction-count-bound**;
and the binding resource is more resident warps per SM. Direction A buys exactly that, **2 blocks/SM
→ ~4 active warps/scheduler (from 2.00)**, by shrinking the weight B smem to the raw-packed 4-bit
form and accepting a small in-loop B-expansion instruction cost. The bet is that the occupancy gain
hides latency better than the added instructions hurt. Per §10 this is the one untried lever that
directly attacks `1 block/SM → 2.00 warps/sched` without adding instructions to the A/balance path.

**The one hard constraint.** 2 blocks/SM on GB10 (48 SMs; shared/SM ≈ 99 KB usable, opt-in per-block
≈ 99 KB, §2) requires **per-block dynamic smem ≤ ~49.5 KB**. The current wide kernel at KD=8 uses
**98,304 B** (mmq_raw.cu:224), so it is hard-pinned to 1 block/SM (2.00 warps/sched, r20). The B
weight tile is the dominant term, and the only one that shrinks when the representation changes.

### 11.1 Tile geometry

A block has **256 threads (8 warps)**, with one block per (token-tile × od-tile). Smem byte formulas
(KDR = chunks/super-block = 256/32 = 8 at KD=8; region map mmq_raw.cu:224):

| region | per block | element | notes |
|---|---|---|---|
| QA8 (activation) | `KDR·T·32` | chunk q8 planes | r22 XOR swizzle, r20 split-phase staging |
| SDA (act d/ssum) | `KDR·T·8` | uint2 (d f16 \| ssum i16) | token pair (t,t+8) per LDS.64 |
| QB EXP (weight) | `8·O·48` | 1 byte/nibble, 48B slot | expanded-qb8 (current, mmq_raw.cu:224) |
| QB RAW (weight) | `O·128` qs plane (or `O·144` full super-block) | 2 nibbles/byte | raw-packed GGUF qs |
| SDS (weight scale) | `KDR·O·8` | float2 (d·sc, −dmin·m) | r15 rank-1 rescale |

Candidate geometry table (bytes; KD=8, KDR=8; T=tokens, O=od-rows):

| geom | QA8 | SDA | QB_exp | SDS | **exp total** | QB_raw | **raw total** | blocks/SM (exp / raw) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **64×128** | 16,384 | 4,096 | 49,152 | 8,192 | **77,824** | 16,384 | **45,056** | 1 / **2** |
| 128×64 | 32,768 | 8,192 | 24,576 | 4,096 | **69,632** | 8,192 | **53,248** | 1 / 1 |
| 64×64 | 16,384 | 4,096 | 24,576 | 4,096 | **49,152** | 8,192 | **32,768** | 2 / 2–3 |

(`exp` = expanded-qb8 with 48B slot; `raw` = 2-nibbles/byte qs plane. `blocks/SM` = per-block ≤
49.5 KB ⇒ 2. `QB_raw` holds the qs plane only; the header scales are staged into SDS separately.)

**Justification (A-reuse vs B-reuse, r23 + r24).** The measured re-read amplification at 128×128 is
**A ≈ 327 MB vs B ≈ 152 MB, so A dominates 2.1:1** (CUDA_OPTIMIZATION.md:392-397). A-re-reads scale
with the od-tile count (`od/O`); B-re-reads with the token-tile count (`nt/T`). A is the **dominant**
stream, so the geometry must keep **O large** and take any shrink on **T**:

- **64×128**: `od/O` is unchanged, so A re-reads stay at base (327 MB); `nt/T` doubles, so B re-reads
  reach 304 MB. Total 631 MB. **B-reuse is sacrificed (the smaller, reusable stream; r24 says "B is
  the reusable operand in dispatch windows") to preserve A-reuse (the 2:1 dominant stream).**
- **64×64** (the only expanded-qb8 2-block shape): `od/O`=2×, so A re-reads reach 654 MB and B
  304 MB, for 958 MB total. That doubles the **dominant** stream, so it is strictly worse than
  64×128.
- **128×64**: 53,248 B raw → 1 block (fails the goal).

**Chosen primary geometry: 64 tokens × 128 od, KDR=8 (KD=8), raw-packed QB → 45,056 B → 2
blocks/SM.** It is the only shape that both (a) reaches 2 blocks/SM and (b) keeps the od tile at 128,
leaving the dominant A-re-read stream untouched.

### 11.2 Warp shape & register budget

Keep the per-warp structure (each warp owns a private 16-od-row slice and reads the full T-token
tile, mmq_raw.cu:224), now over T=64: 8 warps × 16 od-rows = 128 od. mma.m16n8k32 maps
**m = token, n = od** (epilogue `C[i·od + j]`, mmq_raw.cu:224). The audit C-lane map is
`get_i(l) = (l/2)*8 + tid/4`, `get_j(l) = (tid%4)*2 + (l%2)` (mma.cuh:245,262), with
`tile<16,8,int>::ne = I·J/32 = 4` (mma.cuh:226-227):

| quantity | current 128×128 | new 64×128 |
|---|---|---|
| token-groups per warp (m-steps, T/16) | 8 | **4** |
| od-groups per warp (n-steps, 16/8) | 2 | 2 |
| mma per 32-k chunk | 16 | **8** |
| sum[] size (groups × 4 C regs) | `sum[64]` | **`sum[32]`** |
| A-frag ldmatrix per chunk | 8 | **4** |
| B-frag per chunk | 1 ldmatrix.x4 | 1 raw-expand |
| chains per thread | 16 | **8** |

**Register estimate.** Dropping `sum[64]→sum[32]` (−32), halving the A-frag array (`a[8][4]→a[4][4]`,
−16) and the temp C array (`clow[8][2][4]→clow[4][2][4]`, −32) is partially offset by the raw-B
in-loop expansion temps. Estimated **~110–130 regs** (vs current 141–149, r22) — well under the
**255-spill cliff** (the r22 Lever-2 255-reg + 112B-spill is the failure mode to avoid). The halved
A-frag count also lowers the per-chunk shared-load count, partly offsetting the B-expansion ALU (§11.3).

### 11.3 Staging plan & the B-representation decision

One decision in Direction A is unmeasured: how the B weight enters smem.

**(Option 1) expanded-qb8 + ldmatrix (current).** Stage the raw weight, nibble-isolate at staging
(`0x0F0F0F0F`, 1 byte/nibble) into a 48B slot-major layout, and load B-frags with ONE `ldmatrix.x4`
(mmq_raw.cu:224, 4685-4698). **B smem = 8·O·48 = 49,152 B @ O=128 ⇒ 64×128 totals
77,824 B ⇒ 1 block/SM.** It does not reach 2 blocks at any geometry that keeps O=128. **Rejected.**

**(Option 2) raw-nibbles + in-loop expansion (chosen).** Stage the **raw GGUF qs plane, 2 nibbles/byte**
(mask at USE, not at stage, the inverse payload of llama's `x_qs[...]=(qs0>>0)&0x0F0F0F0F`,
mmq-load-tiles.cuh:736-737), `O×128 B` (@ O=128: **16,384 B**), as a **bulk copy** with no staging
ALU, mirroring r18's bulk-copy staging into a raw region. B-frags are then assembled in the compute
loop: `LDS` the packed bytes and PRMT/SHF/LOP3 to spread each 2-nibble byte into two int8. **B smem =
16,384 B ⇒ 64×128 totals 45,056 B ⇒ 2 blocks/SM.** The header scales are staged separately into SDS
(`float2`, `KDR·O·8`), keeping the per-chunk rescale byte-identical to the current kernel.

**The tradeoff, quantified from the r25 census.** Option 2 raises the in-loop instruction count,
because the memory-side fact is already inverted. The census had **ours LDSM 8,064/tile vs theirs
1,792** and **ours shared_ld 8,960 vs theirs 19,346**, so minfer already uses the *leaner*
(ldmatrix) B path. Option 2 moves B back to plain LDS plus unpack: per (warp, chunk), the
B-fragment costs ~1 LDS (was 1 ldmatrix, ~saved 0) + **~30–60 ALU** to unpack 8 rows × 32 nibbles
→ int8. Over the per-tile stream that is ~**+5–10% warp-inst** on the integer-ALU class, already
the dominant surplus at 113,552/tile. The counterweight is that the A-side drops 8 → 4 ldmatrix per
chunk (−4 LDSM/chunk), so the **net instruction move is ~+3–6% total**, an order of magnitude smaller
than the r25-introspection baseline. r25 showed a **−38% integer cut moves wall <0.5%**, so a
**+few-%** instruction change is expected to be ~wall-inert **provided** the occupancy lever fires,
which is exactly the bet under test.

**Kept from minfer / adopted from llama.** Keep **split-phase A staging (r20)** and the **qa8 XOR
swizzle (r22)**, and keep the **rank-1 two-term rescale (r15/r16)** with the
**f16-scale-with-fp32-rescale**. Per §Corrections item 2, the fp16-vs-fp32 attribution is unresolved
at the source level, and the fp32 rescale is what the campaign kept for exactness. Do **NOT** copy
llama's sram layout (sram_stride=76 ints, mmq.cuh:137): it is 1 byte per nibble and is not the
halving. From llama, adopt only the *concept* of a raw nibble B plane, but **packed 2/byte** (the
`block_q4_K.qs[128]` plane, ggml-common.h), which is what actually halves the smem. The dispatch
guard `(id/32)%8 == 0` (src/cuda/methods/init.rs:115) applies unchanged (same pad40 q8 quantize,
src/cuda/methods/init.rs:123).

### 11.4 Numerics

Raw-nibble semantics are **exactly** the r13-era two-term rescale (the parity-safe form, r15/r16-verified):

- The mma consumes the **unsigned 0..15 nibble** as the int8 B operand (upper nibble zero ⇒ positive
  int8), so the int accumulator holds `C_int = Σ_k nib(k)·act(k)`, nib ∈ **[0,15]**.
- At accumulate (per chunk, fp32): `sum += da·dsv·C_int + dma·dmv` with `da = act d`,
  `dsv = d·sc`, `dma = da·ssum`, `dmv = −dmin·m` (mmq_raw.cu:224). This is the exact
  `d·s·nib − dmin·m` dequant form. **There is no `(nib − m)` centering anywhere**: that fold is
  proven wrong for q4_K because the dmin offset is scaled per sub-block (`−dmin·m`, not a fixed
  subtraction), the "82.896 diff mode" lesson. mma is `.s32.s8.s8.s32` (mmq_raw.cu:224);
  the f32-accumulate spelling does not exist (r15).
- **fp32 write-back epilogue** (adopt llama's): `sum[]` is already fp32 at the rescale, so the
  epilogue is a plain per-value `C[i·od + j] = sum[...]` global store (mmq_raw.cu:224). No fp16
  appears anywhere in the mma→store path; llama's Q4_K `write_back` is likewise a plain fp32 store
  (mmq.cuh:519).

### 11.5 Risk table

| # | risk | consequence | guard / signal |
|---|---|---|---|
| 1 | **Nibble-layout mistake** at in-loop unpack (wrong nibble=k, sign-extend the high 4 bits, double dmin) | the r13-era **82.896 max-diff** parity mode | `cuda_prefill_mmq` parity arm (§11.6) must run BEFORE the first perf run; a garbage-magnitude diff (like r14's uint4-tiling corrupting qb8) = layout bug; ~1e-6 diff = legit fp rounding. |
| 2 | **Token identity** — any fp add reordering | greedy token identity diverges | the design does NOT reorder (same per-chunk mma + same two-term fp fold order); still gate on greedy-32 (r24 rung-3 convention). |
| 3 | **Smem-cap overrun** (the r7-era silent-attr-failure regression, phantom 2124) | launcher quietly fallback/corrupts | launcher re-derives smem and **return 0** (→ narrow fallback, src/cuda/methods/init.rs:) if over cap; `cudaFuncSetAttribute` result checked (mmq_raw.cu:224, 4795-4798). KD=8 @ 45,056 B safe; KD=16 or O=256 would not be. |
| 4 | **Register spill at KD=8** (in-loop B-expand temps + sum[32]) | ptxas → 255 regs + local spill (the r22 Lever-2 failure) | `-Xptxas -v` gate: expect ~110–130 regs, 0 spill; `REG > 160` → risk. |
| 5 | **Occupancy gained but wall flat** (ncu ~4 warps/sched, duration unchanged) | falsifies the occupancy hypothesis | this is the designed kill criterion (§11.8), not a bug — it closes the line. |
| 6 | **A-side re-staging for the smaller T** | more A per od-tile | A re-reads unchanged (od/O held at 128); only B re-reads grow (the designed sacrifice). |

### 11.6 Phase-2 gate plan (in order)

1. **Build + correctness.** `cargo build --features cuda`; the new env gate **`MINFER_MMQ_RAW_NB=1`**
   selects the raw-nibble variant as a **parallel kernel**. It never replaces
   `mmq_raw_wide_nt_kernel` in this phase; the existing wide kernel remains the default raw path.
2. **Parity.** `MINFER_MMQ=1 MINFER_MMQ_RAW=1 MINFER_MMQ_RAW_WIDE=1 MINFER_MMQ_RAW_KD=4` (KD defaults
   to 8; the KD=8 default path is likewise gated). Gate: ≤1e-3 max-diff parity vs the host reference.
3. **Greedy token identity.** greedy-32 output identical to the default path (r24 rung-3).
4. **Perf (interleaved 3× medians, relative bar).** `≥ +1.5%` over the **re-measured** baseline (r24
   convention; current baseline KD=8 ~1385, KD=4 ~1366 tok/s). The relative bar supersedes the
   absolute ≥1350 bar because the baseline already clears 1350.
5. **ncu occupancy + stall re-check.** `sm__warps_active`/sched should read **~4** at 2 blocks/SM;
   `long_scoreboard` should fall from ~2.92 (post-r20) toward llama's ~1.15; duration/GMAC (r13 target
   ≤107.7 μs/GMAC; llama parity ≈41 μs/GMAC — but the gate is the relative wall bar).
6. **Suite.** 166/0/3.

### 11.7 Kill criteria (variant abandoned)

- **Parity unresolvable after 3 attempts** (a nibble/dmin layout bug surviving 3 fixes), **or**
- **Occupancy achieved (ncu reads ~4 warps/sched) but wall < baseline**, which **falsifies the
  occupancy hypothesis** and closes Direction A (it would show that, like r23's FA TKV=32
  2-blocks/SM, the 2× k-loop fixed costs and added in-loop ALU consume the latency-hiding gain), **or**
- **Register spill at KD=8** that cannot be recovered without dropping to a smaller O.

### 11.8 The per-round records — consolidated into the step documents

The round-by-round records that followed here (r28 → r59, formerly §11.8–§11.37)
were kept round for round in BOTH this document and the per-step documents, which
doubled the surface that had to stay honest. On 2026-09-10 they were consolidated.
The authoritative copies are:

- **`CUDA_OPTIMIZATION.md` §0**: one row per round (commit, measured delta,
  status, one-line lesson), rows r28–r59;
- **`cuda_optimization_steps/31–64`**: one standalone chapter per round
  (31 = r28 NB kernel … 64 = r60 promotion), indexed by the master table's
  Part III/IV tables.

Anchors for older cross-references: former §11.8 = r28 Phase-2 outcome,
§11.26 = r47, §11.34 = r55, §11.36 = r58, §11.37 = r59. The design body above
(§11.1–§11.7) keeps the Direction-A design: tile geometry, warp shape, staging
plan, numerics, risk table, gate plan, and kill criteria.


## 12. The other side of the dispatch — MMVQ and the small-M chain

Recorded after step doc 81 (2026-09-10). Doc 81 measured minfer's batched
verify step at 0.52× per-token amortization and closed the D5 campaign: nt=2–15
falls into a legacy kernel whose grid is `grid(od/4, nt)`, i.e. one full weight
re-stream per token at ~125 GB/s. The external reference (doc 81 §4.1) showed
llama.cpp landing at 1.00× on the same pair. The mechanism behind both numbers is
the dispatch chain **upstream** of MMQ, which §1 does not cover: on small batch
sizes llama.cpp never reaches the `should_use_mmq` question, because MMVQ answers
first, and the MMVQ kernel's structure makes weight traffic independent of M.

### 12.1 The full quantized mul_mat dispatch chain — no hole

`ggml_cuda_mul_mat` (ggml-cuda.cu:1836–1872) dispatches quantized weights in
this order:

1. **MMVF**: `should_use_mmvf` (ggml-cuda.cu:1840), the f16-activation vector
   kernel over thin matrices / small batches (GGML types without quant
   vec-dot support).
2. **MMF**: `should_use_mmf` (ggml-cuda.cu:1860), f32/f16 GEMV for small
   batches on f16/f32 weights.
3. **MMVQ**: `should_use_mmvq` (ggml-cuda.cu:1864, impl mmvq.cu:318), the
   quantized vector kernel, with gate `MMVQ_MAX_BATCH_SIZE = 8` (mmvq.cuh:3)
   and **per-arch tuned threshold tables** (mmvq.cu:320–361):
   - Ada / RTX 4090: Q2_K ≤ 4, Q3_K ≤ 6, everything else ≤ 8;
   - Blackwell / RTX 5090: Q2_K–Q4_K ≤ 5, Q5_K ≤ 6, Q6_K ≤ 7;
   - **DGX Spark GB10** (mmvq.cu:348–355, "tuned on DGX Spark GB10"):
     Q2_K ≤ 6, everything else ≤ 8. The reference tunes the 2–8 window per chip;
     it never leaves it unhandled.
4. **MMQ**: `should_use_mmq` (ggml-cuda.cu:1868, impl mmq.cu:259), Turing+
   mma → true for **any** ne11 (§1).
5. cuBLAS: only for types MMQ does not support.

So every M has a dedicated kernel: 1–8 → MMVQ, 9–∞ → MMQ. minfer's hole
(nt=2–15 → legacy `*_f32_matmul`, from the `nt >= 16` tiled-GEMM gate at
`src/cuda/methods/weights.rs:593` and the `nt == 1` MMVQ gates, e.g. `src/cuda/methods/weights.rs:671`)
is exactly the seam between two tuned regimes that this chain does not
have.

### 12.2 The MMVQ kernel — M lives in registers, not in the grid

`mul_mat_vec_q` (mmvq.cu:585). The launch grid is
`(od_rows / rows_per_cuda_block, channel, sample)`. **ne11 is not a grid
dimension**: `rows_per_cuda_block` comes from the per-arch MMVQ parameter
table, `calc_rows_per_block` (mmvq.cu:563, 602). Each block owns a few
weight rows, streams each weight block ONCE per K-iteration, and dots it
against ALL M tokens:

```c
float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};   // mmvq.cu:693
for (int kbx = ...; kbx < blocks_per_row_x; kbx += blocks_per_iter) {  // K loop
    ...                                                  // weight block loads
    for (int j = 0; j < ncols_dst; ++j) {                // mmvq.cu:724 — ALL M tokens
        for (int i = 0; i < rows_per_cuda_block; ++i)
            tmp[j][i] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], ...);
```

The kernel is template-instantiated per `c_ncols_dst` = 1…8. The M token
activations are register/L1-resident, so DRAM weight traffic equals the nt=1 case
**by construction**. GB10 even has a dedicated L2-prefetch branch inside this K
loop (`__CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK`, mmvq.cu:704–723,
`mmvq_prefetch_l2` at distance 2 K-iterations).

### 12.3 MMQ at small M — the M-tile floors at 8

For ne11 above the MMVQ gate, MMQ selects its M-tile J with
`ggml_cuda_mmq_get_J_max` (mmq.cuh:366–374): the largest per-arch configured
tile ≤ ne11, stepping down in multiples of 8 (J ≤ 512, config tables
`mmq-config-*.cuh`). M=9–15 runs as a partial J=8 tile sweep. Weights still
stream once; an under-filled tile costs compute, not bandwidth. (Tile I/J
semantics: §2.)

### 12.4 The invariant, and the contrast with minfer

Design invariant: **M never appears in the launch grid as a dimension that
multiplies weight traffic**. It is either a register loop (MMVQ, ≤8) or a tiled
dimension with partial-tile masking (MMQ, ≥9). minfer's legacy kernel violates
it: `launch_q4_k_f32_matmul` (src/cuda/kernels/matmul_f32act.cu:673) builds
`dim3 grid((od + NR0*NSG - 1)/(NR0*NSG),
nt, 1)`, with grid.y = nt, so it does one full weight pass per token on a 64-thread
f32-dequantizing kernel at ~125 GB/s (vs the MMVQ path's ~238 GB/s). That is the
measured 34.9 ms/token linear regime of doc 81 §4 (4.36 GiB / 125 GB/s ≈ 34.9 ms),
and the 14× gap at nt=8 (277.5 ms vs ≈ 18–20 ms weights-once):

| nt | llama.cpp path | weight passes | minfer path | weight passes |
|---|---|---|---|---|
| 1 | MMVQ | 1 | MMVQ (`nt == 1` gate) | 1 |
| 2–8 | MMVQ (tokens in registers) | 1 | legacy f32 kernel | **nt** |
| 9–15 | MMQ (partial J=8 tiles) | 1 | legacy f32 kernel | **nt** |
| ≥ 16 | MMQ | 1 | tiled MMQ GEMM | 1 |

Fix shape for minfer (a future-feature fix, not a D5 revival; doc 81 §5): lift
the MMVQ `nt == 1` gate to `nt <= 8` (the register-loop structure extends
directly; the activations of 8 tokens are 8·id/32 q8 blocks ≈ negligible), or let
the tiled GEMM accept nt < 16 with partial-tile masking. Either restores the
weights-once invariant; §11's Direction-A raw-nibble kernel would also close it
if it ever lands.
