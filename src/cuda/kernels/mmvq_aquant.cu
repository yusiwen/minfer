// src/cuda/kernels/mmvq_aquant.cu — CUDA kernel source for minfer (issue #263 step 2).
//
// Includes the shared declarations/helpers from `common.cuh`; the
// launchers below live in the translation unit that instantiates the
// kernels they launch (no `-rdc`, no cross-TU template reference).
#include "common.cuh"


// ─── 8e-reversal: llama.cpp MMVQ structure for DECODE (nt == 1) ───────────
// The original 8e verdict ("116 GB/s = the platform's streaming limit") was
// wrong: a plain read-only kernel does 252.7 GB/s on GB10 (93% of the 273
// GB/s theoretical). The f32-activation kernel achieved only ~46% because it
// runs 2 warps x 4 rows with each lane serially processing whole 144B blocks
// (~28K threads in flight at 7B ffn_down) — not enough parallelism to hide
// LPDDR latency. llama.cpp's mul_mat_vec_q uses ONE output row per block
// with the row's (block, 32-element sub-block) units spread round-robin over
// 256 threads (8 warps), int dp4a dots over q8-quantized activations, and a
// block-wide reduction — ~917K threads in flight at the same shape.
// Measured (bench8e2, L2-defeated, 7B shapes): 194–207 GB/s vs 112–117,



// 40B layout: 2B f16 d, 2B pad, 32B int8 payload (offset 4), 4B i32 sum of the
// quantized values (offset 36 — the pad40 slack). The sum feeds the MMQ prefill
// GEMM's min-term correction (llama.cpp's q8_1 "s"); the MMVQ decode kernels
// only read d and the payload, so the extra word is invisible to them.
__global__ void quantize_q8_0_pad40(
    const float* __restrict__ x,
    uint8_t* __restrict__ y,
    int dim, int nt, int cm
) {
    int nb = dim / 32;
    int total = nt * nb;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int t = tid / nb;
    int b = tid % nb;
    const float* src = x + (size_t)t * dim + b * 32;
    // record 127: `cm` writes the blocks CHUNK-major (a 32-k chunk's tokens
    // contiguous) so the MMQ prefill's A staging reads a chunk as one coalesced
    // run. Same bytes, same math.
    uint8_t* dst = cm ? y + ((size_t)b * nt + t) * Q8PB
                      : y + ((size_t)t * nb + b) * Q8PB;
    // P6: tree-reduced amax (the serial fmaxf chain was latency-bound)
    // and 16B loads / 4B register-packed stores. Math is bit-identical:
    // max is exact for any association, the rintf pass is unchanged.
    float4 sv[8];
    #pragma unroll
    for (int v = 0; v < 8; v++)
        sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
    float am = 0.0f;
    #pragma unroll
    for (int v = 0; v < 8; v++)
        am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                             fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
    float d = am / 127.0f;
    float di = (d != 0.0f) ? 1.0f / d : 0.0f;
    *reinterpret_cast<__half*>(dst) = __float2half(d);
    int s = 0;
    uint32_t packed[8];
    #pragma unroll
    for (int v = 0; v < 8; v++) {
        const float* e = &sv[v].x;
        uint32_t p = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int q = int(rintf(e[j] * di));
            q = max(-128, min(127, q));
            p |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
            s += q;
        }
        packed[v] = p;
    }
    #pragma unroll
    for (int v = 0; v < 8; v++)
        *reinterpret_cast<uint32_t*>(dst + 4 + 4 * v) = packed[v];
    *reinterpret_cast<uint32_t*>(dst + 36) = uint32_t(s);
}

// 36B layout: 2B f16 d, 2B pad, 32B int8 payload (offset 4). Identical math to
// quantize_q8_0_pad40, but the 4-byte tail sum is not stored: the q8_0-weight
// MMQ arm has no min term, so that sum is never read (#977 P1 / B-prime).
#define Q8PB36 36
__global__ void quantize_q8_0_pad36(
    const float* __restrict__ x,
    uint8_t* __restrict__ y,
    int dim, int nt, int cm
) {
    int nb = dim / 32;
    int total = nt * nb;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int t = tid / nb;
    int b = tid % nb;
    const float* src = x + (size_t)t * dim + b * 32;
    uint8_t* dst = cm ? y + ((size_t)b * nt + t) * Q8PB36
                      : y + ((size_t)t * nb + b) * Q8PB36;
    float4 sv[8];
    #pragma unroll
    for (int v = 0; v < 8; v++)
        sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
    float am = 0.0f;
    #pragma unroll
    for (int v = 0; v < 8; v++)
        am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                             fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
    float d = am / 127.0f;
    float di = (d != 0.0f) ? 1.0f / d : 0.0f;
    *reinterpret_cast<__half*>(dst) = __float2half(d);
    *reinterpret_cast<uint16_t*>(dst + 2) = 0;
    uint32_t packed[8];
    #pragma unroll
    for (int v = 0; v < 8; v++) {
        const float* e = &sv[v].x;
        uint32_t p = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int q = int(rintf(e[j] * di));
            q = max(-128, min(127, q));
            p |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
        }
        packed[v] = p;
    }
    #pragma unroll
    for (int v = 0; v < 8; v++)
        *reinterpret_cast<uint32_t*>(dst + 4 + 4 * v) = packed[v];
}

// #977 lever B: quantize the activations into the panel kernel's PRE-SWIZZLED
// qa8 / sda_q smem images, so the kernel's staging becomes a linear 16-byte copy.
//
// Per (128-token block tb, k-tile kt):
//   qs slice  = KDR*128*32 B — granule (kd, r, h) at
//     (kd*128 + (r & ~3))*32 + ((((r & 3) << 1) + h) ^ ((r >> 2) & 7))*16
//   sda slice = KDR*128*8 B — word (kd*128 + (r>>4)*8 + (r&7))*2 + ((r>>3)&1)
//     holds the f32 bits of d (the Q80 scale layout).
__global__ void quantize_q8_0_a_swz(
    const float* __restrict__ x, uint8_t* __restrict__ yq,
    uint32_t* __restrict__ ys, int dim, int nt, int ntb, int nktile, int kdr
) {
    int nb = dim / 32;
    int chunks = nktile * kdr;
    long long rows = (long long)ntb * 128;
    long long total = rows * chunks;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int tok = (int)(tid / chunks);
    int c = (int)(tid % chunks);
    int tb = tok >> 7, r = tok & 127;
    int kt = c / kdr, kd = c % kdr;
    int valid = (tok < nt && c < nb);

    size_t qslice = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32;
    int sw0 = ((r & 3) << 1) ^ ((r >> 2) & 7);
    int sw1 = (((r & 3) << 1) + 1) ^ ((r >> 2) & 7);
    uint8_t* p0 = yq + qslice + (size_t)(kd * 128 + (r & ~3)) * 32 + (size_t)sw0 * 16;
    uint8_t* p1 = yq + qslice + (size_t)(kd * 128 + (r & ~3)) * 32 + (size_t)sw1 * 16;
    size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                + (size_t)((r >> 3) & 1);

    uint32_t packed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d = 0.0f;
    if (valid) {
        const float* src = x + (size_t)tok * dim + c * 32;
        float am = 0.0f;
        float4 sv[8];
        #pragma unroll
        for (int v = 0; v < 8; v++) {
            sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                                 fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
        }
        d = am / 127.0f;
        float di = (d != 0.0f) ? 1.0f / d : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; v++) {
            const float* e = &sv[v].x;
            uint32_t w = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int q = int(rintf(e[j] * di));
                q = max(-128, min(127, q));
                w |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
            }
            packed[v] = w;
        }
    }
    *reinterpret_cast<uint4*>(p0) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    *reinterpret_cast<uint4*>(p1) = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    float dh = __half2float(__float2half(d));  // the layout stored f16 d then f32
    ys[sidx] = __float_as_uint(dh);
}

// --- P6 r34: transposed-A q8_0 quantize prepass ----------------------------
// Quantizes activations to q8_0 and writes the result PRE-TRANSPOSED into the
// exact layout mmq_raw_nb_bt_kernel stages via bulk LDG->STS (llama.cpp's
// quantize_mmq_q8_1 design; the transpose that the NB kernel used to do per
// (block, k-tile) is hoisted into this one-per-GEMM prepass). The qs plane is
// emitted swizzled per-64-token-block ([ntb][nchunk_pad][2048]) and the d|ssum
// packed scale into [ntb][nchunk_pad][256], both byte-identical (after the
// stored swizzle) to what the old NB smem staging produced — the quantized
// values (qs bytes, d, ssum) are bit-identical to quantize_q8_0_pad40, only
// reordered. #1068: nchunk_pad rounds nchunk to the raw kernel's 8-chunk KDR
// tile and zero-fills the tail chunks, so a non-256 tail GEMM's bulk A staging
// never reads past a token block. Full-tile shapes keep nchunk_pad == nchunk.
__global__ void quantize_q8_0_pad40_t(
    const float* __restrict__ x,
    uint8_t* __restrict__ yqs,    // [ntb][nchunk_pad][2048]
    uint8_t* __restrict__ ysda,   // [ntb][nchunk_pad][256]
    int dim, int nt, int nchunk, int nchunk_pad, int ntb
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pad = ntb * MMQ_A_BLK * nchunk_pad;
    if (tid >= total_pad) return;
    int t = tid / nchunk_pad;
    int b = tid % nchunk_pad;
    const int r = t & (MMQ_A_BLK - 1);  // local token 0..63
    const int tb = t >> 6;              // 64-token block index

    // Quantize (t, b). For the padded tail tokens (t >= nt) emit zeros so the
    // transposed buffer is deterministic regardless of buffer reuse; those rows
    // are never written to C (the kernel's write-back guards i < nt).
    float d = 0.0f; int ssum = 0; uint32_t packed[8];
    #pragma unroll
    for (int v = 0; v < 8; v++) packed[v] = 0;
    if (t < nt && b < nchunk) {
        const float* src = x + (size_t)t * dim + b * 32;
        float4 sv[8];
        #pragma unroll
        for (int v = 0; v < 8; v++)
            sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
        float am = 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; v++)
            am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                                 fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
        d = am / 127.0f;
        float di = (d != 0.0f) ? 1.0f / d : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; v++) {
            const float* e = &sv[v].x;
            uint32_t p = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int q = int(rintf(e[j] * di));
                q = max(-128, min(127, q));
                p |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
                ssum += q;
            }
            packed[v] = p;
        }
    }

    // Swizzled qs write — byte-identical to the NB kernel's old smem staging
    // (qa8 + (R&~3)*32 + ((((R&3)<<1 + (u>>2)) ^ ((R>>2)&7)) << 4) + (u&3)*4).
    const int t4 = r & 3, grp = r & ~3;
    const int xswz = (r >> 2) & 7;
    size_t qbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_QASZ + grp * 32;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        const int off = (((t4 * 2 + (u >> 2)) ^ xswz) << 4) + (u & 3) * 4;
        *reinterpret_cast<uint32_t*>(yqs + qbase + off) = packed[u];
    }
    // Packed d|ssum (r31 Q-major region split of the old sda_q).
    const int g = r >> 4, t15 = r & 15, q = t15 & 7, half = t15 >> 3;
    const int rg = g >> 1, gsel = g & 1;
    size_t sbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_SDASZ
                   + (rg * 32 + q * 4 + gsel * 2 + half) * 4;
    __half dh = __float2half(d);
    uint16_t dbits = *reinterpret_cast<uint16_t*>(&dh);
    *reinterpret_cast<uint32_t*>(ysda + sbase) =
        (uint32_t)dbits | ((uint32_t)(uint16_t)ssum << 16);
}

// --- P6 r51: producer-fused A-quantize (rms_norm / swiglu -> pad40_t) ------
// Fuses the MMQ A-quantize prepass INTO its producers: in the qwen2 prefill
// graph every rms_norm/swiglu output is EXCLUSIVELY a GEMM input, so the
// standalone prepass re-reads data the producer JUST wrote (r47 table: the
// prepass was 7.4% of the wall after r49's shared-A dedup). Each fused
// kernel emits the producer's f32 output (bit-identical to the standalone
// kernel: same per-element expressions, same reduction mapping/order) AND
// the pad40_t transposed quantize plane (bit-identical to
// quantize_q8_0_pad40_t: the quantize body and swizzled stores are that
// kernel's code verbatim, reading the just-written rows back through L1/L2).
// The plane is consumed through the r49 MmqCache — the host wrapper
// registers it keyed on the f32 output's device pointer, so prefill_mmq
// needs no change. Gated by MINFER_MMQ_A_FUSE=1 ANDed with the full MMQ
// gate set; see CudaState::rms_norm_quant / swiglu_quant (src/cuda.rs).
// #1074: the plane is padded to `nchunk_pad` (the raw-NB kernel's 8-chunk KDR
// k-tiles) and the tail chunks are zero-filled, so a legacy raw-NB tail shape
// (e.g. Qwen2.5-0.5B hidden 896) can also take the fused producer path.

__global__ void rms_norm_quant_f32_t(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint8_t* __restrict__ yqs,   // [ntb][nchunk_pad][2048] swizzled qs plane
    uint8_t* __restrict__ ysda,  // [ntb][nchunk_pad][256] packed d|ssum
    int d, float eps, int n, int nchunk, int nchunk_pad, int ntb
) {
    // Phase 1: rms_norm — one warp per row, lane mapping and accumulation
    // order identical to rms_norm_f32 (bit-identical output).
    const int row = blockIdx.x * RMSQ_RPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & (WARP - 1);
    if (row < n) {
        int d4 = d / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x + row * d);
        float ss = 0.0f;
        for (int i = lane; i < d4; i += WARP) {
            float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_reduce_sum(ss);
        float scale = rsqrtf(ss / (float)d + eps);
        float4* y4 = reinterpret_cast<float4*>(y + row * d);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = lane; i < d4; i += WARP) {
            float4 wv = w4[i];
            float4 xv = x4[i];
            y4[i].x = xv.x * scale * wv.x;
            y4[i].y = xv.y * scale * wv.y;
            y4[i].z = xv.z * scale * wv.z;
            y4[i].w = xv.w * scale * wv.w;
        }
    }
    __syncthreads();
    // Phase 2: quantize this block's rows into the pad40_t plane — the
    // quantize_q8_0_pad40_t body verbatim (one thread per (token, chunk),
    // strided over the block's 8 rows). The grid covers the 64-padded token
    // count, so the padded tail rows are zero-filled exactly like the
    // standalone prepass (deterministic plane regardless of scratch reuse);
    // the same holds for `nchunk_pad > nchunk` tail chunks (#1074).
    const int row0 = blockIdx.x * RMSQ_RPB;
    const int nrows = min(RMSQ_RPB, ntb * 64 - row0);
    const int tasks = nrows * nchunk_pad;
    for (int k = threadIdx.x; k < tasks; k += blockDim.x) {
        const int t = row0 + k / nchunk_pad;
        const int b = k % nchunk_pad;
        const int r = t & (MMQ_A_BLK - 1);
        const int tb = t >> 6;
        float dsc = 0.0f; int ssum = 0; uint32_t packed[8];
        #pragma unroll
        for (int v = 0; v < 8; v++) packed[v] = 0;
        if (t < n && b < nchunk) {
            const float* src = y + (size_t)t * d + b * 32;
            float4 sv[8];
            #pragma unroll
            for (int v = 0; v < 8; v++)
                sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
            float am = 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; v++)
                am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                                     fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
            dsc = am / 127.0f;
            float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; v++) {
                const float* e = &sv[v].x;
                uint32_t p = 0;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int q = int(rintf(e[j] * di));
                    q = max(-128, min(127, q));
                    p |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
                    ssum += q;
                }
                packed[v] = p;
            }
        }
        const int t4 = r & 3, grp = r & ~3;
        const int xswz = (r >> 2) & 7;
        size_t qbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_QASZ + grp * 32;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            const int off = (((t4 * 2 + (u >> 2)) ^ xswz) << 4) + (u & 3) * 4;
            *reinterpret_cast<uint32_t*>(yqs + qbase + off) = packed[u];
        }
        const int g = r >> 4, t15 = r & 15, qq = t15 & 7, h15 = t15 >> 3;
        const int rg = g >> 1, gsel = g & 1;
        size_t sbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_SDASZ
                       + (rg * 32 + qq * 4 + gsel * 2 + h15) * 4;
        __half dh = __float2half(dsc);
        uint16_t dbits = *reinterpret_cast<uint16_t*>(&dh);
        *reinterpret_cast<uint32_t*>(ysda + sbase) =
            (uint32_t)dbits | ((uint32_t)(uint16_t)ssum << 16);
    }
}

// Fused swiglu + pad40_t quantize: one block per token row. Phase 1 computes
// dst = silu(gate) * up coalesced (per-element expression identical to
// swiglu_f32 — bit-identical output); phase 2 re-quantizes the row's chunks
// with the quantize_q8_0_pad40_t body verbatim, reading dst back through
// L1/L2 (rows this block just wrote — a cross-thread register hand-off would
// need the amax groups and lane mapping to align, and an uncoalesced f32
// store pattern would cost more than the L2 re-read).
__global__ void swiglu_quant_f32_t(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    uint8_t* __restrict__ yqs,   // [ntb][nchunk_pad][2048]
    uint8_t* __restrict__ ysda,  // [ntb][nchunk_pad][256]
    int dim, int nt, int nchunk, int nchunk_pad, int ntb
) {
    const int t = blockIdx.x;  // one token row per block (grid = ntb*64)
    if (t < nt) {
        const float4* g4 = reinterpret_cast<const float4*>(gate + (size_t)t * dim);
        const float4* u4 = reinterpret_cast<const float4*>(up + (size_t)t * dim);
        float4* o4 = reinterpret_cast<float4*>(dst + (size_t)t * dim);
        const int n4 = dim / 4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 gv = g4[i];
            float4 uv = u4[i];
            float4 ov;
            ov.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
            ov.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
            ov.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
            ov.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
            o4[i] = ov;
        }
    }
    __syncthreads();
    const int r = t & (MMQ_A_BLK - 1);
    const int tb = t >> 6;
    for (int b = threadIdx.x; b < nchunk_pad; b += blockDim.x) {
        float dsc = 0.0f; int ssum = 0; uint32_t packed[8];
        #pragma unroll
        for (int v = 0; v < 8; v++) packed[v] = 0;
        if (t < nt && b < nchunk) {
            const float* src = dst + (size_t)t * dim + b * 32;
            float4 sv[8];
            #pragma unroll
            for (int v = 0; v < 8; v++)
                sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
            float am = 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; v++)
                am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                                     fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
            dsc = am / 127.0f;
            float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; v++) {
                const float* e = &sv[v].x;
                uint32_t p = 0;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int q = int(rintf(e[j] * di));
                    q = max(-128, min(127, q));
                    p |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
                    ssum += q;
                }
                packed[v] = p;
            }
        }
        const int t4 = r & 3, grp = r & ~3;
        const int xswz = (r >> 2) & 7;
        size_t qbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_QASZ + grp * 32;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            const int off = (((t4 * 2 + (u >> 2)) ^ xswz) << 4) + (u & 3) * 4;
            *reinterpret_cast<uint32_t*>(yqs + qbase + off) = packed[u];
        }
        const int g = r >> 4, t15 = r & 15, qq = t15 & 7, h15 = t15 >> 3;
        const int rg = g >> 1, gsel = g & 1;
        size_t sbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_SDASZ
                       + (rg * 32 + qq * 4 + gsel * 2 + h15) * 4;
        __half dh = __float2half(dsc);
        uint16_t dbits = *reinterpret_cast<uint16_t*>(&dh);
        *reinterpret_cast<uint32_t*>(ysda + sbase) =
            (uint32_t)dbits | ((uint32_t)(uint16_t)ssum << 16);
    }
}

// #1002: q8_0 panel-A producer fusion. These two kernels emit the EXACT
// `qa8`/`sda` image that `quantize_q8_0_a_swz` builds for the panel kernel
// (128-token blocks, KDR k-tiles, f32-bits scale plane), but compute the
// producer in the same pass — no f32 write/read round trip is required for the
// matmul. They still write the f32 output (mode-1 semantics) because the
// graph can keep that output live for a fallback consumer; the standalone
// prepass is skipped only through the MmqCache record.
//
// Bit-identity follows the mode-1 fused producers: phase 1 uses the producer's
// own expression/accumulation order, phase 2 uses the standalone quantize
// math; fmax and the group shuffle reductions are exact for finite values.
__global__ void rms_norm_quant_swz(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint8_t* __restrict__ yq,
    uint32_t* __restrict__ ys,
    int d, float eps, int n, int nktile, int kdr
) {
    const int row = blockIdx.x * RMSQ_RPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & (WARP - 1);
    const int nb = d >> 5;
    const int r = row & 127;
    const int tb = row >> 7;
    if (row >= n) {
        // Zero-fill this padded row exactly like quantize_q8_0_a_swz.
        for (int c = lane; c < nb; c += WARP) {
            const int kt = c / kdr, kd = c % kdr;
            const size_t qbase = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32
                               + (size_t)(kd * 128 + (r & ~3)) * 32;
            const int sw0 = ((r & 3) << 1) ^ ((r >> 2) & 7);
            *reinterpret_cast<uint4*>(yq + qbase + (size_t)sw0 * 16) =
                make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(yq + qbase + (size_t)(sw0 ^ 1) * 16) =
                make_uint4(0, 0, 0, 0);
            const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                              + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                              + ((r >> 3) & 1);
            ys[sidx] = 0;
        }
        return;
    }
    const int d4 = d / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * d);
    float ss = 0.0f;
    for (int i = lane; i < d4; i += WARP) {
        float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum(ss);
    const float scale = rsqrtf(ss / (float)d + eps);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + (size_t)row * d);
    const int swizzle_x = (r >> 2) & 7;
    for (int k = 0; k < d4 / WARP; k++) {
        const int i = k * WARP + lane;
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        const float v0 = xv.x * scale * wv.x;
        const float v1 = xv.y * scale * wv.y;
        const float v2 = xv.z * scale * wv.z;
        const float v3 = xv.w * scale * wv.w;
        y4[i] = make_float4(v0, v1, v2, v3);
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float dsc = am / 127.0f;
        const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
        const int q0 = max(-128, min(127, int(rintf(v0 * di))));
        const int q1 = max(-128, min(127, int(rintf(v1 * di))));
        const int q2 = max(-128, min(127, int(rintf(v2 * di))));
        const int q3 = max(-128, min(127, int(rintf(v3 * di))));
        const uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                         | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                         | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                         | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        const int u = lane & 7;
        const int c = k * 4 + (lane >> 3);
        const int kt = c / kdr, kd = c % kdr;
        const size_t qbase = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32
                           + (size_t)(kd * 128 + (r & ~3)) * 32;
        const int sw = ((((r & 3) << 1) + (u >> 2)) ^ swizzle_x);
        *reinterpret_cast<uint32_t*>(yq + qbase + (size_t)sw * 16
                                     + (size_t)(u & 3) * 4) = p;
        if (u == 0) {
            const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                              + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                              + ((r >> 3) & 1);
            ys[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
        }
    }
}

// #1006: skip-write counterpart of rms_norm_quant_swz. The q8_0 plane math is
// unchanged; the only removed work is the f32 global store. The f32 buffer
// remains the caller's cache key and is never written by this kernel.
__global__ void rms_norm_quant_swz_nw(
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint8_t* __restrict__ yq,
    uint32_t* __restrict__ ys,
    int d, float eps, int n, int nktile, int kdr
) {
    const int row = blockIdx.x * RMSQ_RPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & (WARP - 1);
    const int nb = d >> 5;
    const int r = row & 127;
    const int tb = row >> 7;
    if (row >= n) {
        // Zero-fill this padded row exactly like quantize_q8_0_a_swz.
        for (int c = lane; c < nb; c += WARP) {
            const int kt = c / kdr, kd = c % kdr;
            const size_t qbase = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32
                               + (size_t)(kd * 128 + (r & ~3)) * 32;
            const int sw0 = ((r & 3) << 1) ^ ((r >> 2) & 7);
            *reinterpret_cast<uint4*>(yq + qbase + (size_t)sw0 * 16) =
                make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(yq + qbase + (size_t)(sw0 ^ 1) * 16) =
                make_uint4(0, 0, 0, 0);
            const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                              + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                              + ((r >> 3) & 1);
            ys[sidx] = 0;
        }
        return;
    }
    const int d4 = d / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * d);
    float ss = 0.0f;
    for (int i = lane; i < d4; i += WARP) {
        float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum(ss);
    const float scale = rsqrtf(ss / (float)d + eps);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const int swizzle_x = (r >> 2) & 7;
    for (int k = 0; k < d4 / WARP; k++) {
        const int i = k * WARP + lane;
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        const float v0 = xv.x * scale * wv.x;
        const float v1 = xv.y * scale * wv.y;
        const float v2 = xv.z * scale * wv.z;
        const float v3 = xv.w * scale * wv.w;
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float dsc = am / 127.0f;
        const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
        const int q0 = max(-128, min(127, int(rintf(v0 * di))));
        const int q1 = max(-128, min(127, int(rintf(v1 * di))));
        const int q2 = max(-128, min(127, int(rintf(v2 * di))));
        const int q3 = max(-128, min(127, int(rintf(v3 * di))));
        const uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                         | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                         | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                         | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        const int u = lane & 7;
        const int c = k * 4 + (lane >> 3);
        const int kt = c / kdr, kd = c % kdr;
        const size_t qbase = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32
                           + (size_t)(kd * 128 + (r & ~3)) * 32;
        const int sw = ((((r & 3) << 1) + (u >> 2)) ^ swizzle_x);
        *reinterpret_cast<uint32_t*>(yq + qbase + (size_t)sw * 16
                                     + (size_t)(u & 3) * 4) = p;
        if (u == 0) {
            const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                              + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                              + ((r >> 3) & 1);
            ys[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
        }
    }
}

// #1002: SwiGLU counterpart of rms_norm_quant_swz. One block per token row;
// the 8-lane groups map one 32-element chunk, matching quantize_q8_0_a_swz's
// per-chunk math and output layout. Padded rows get all-zero chunks.
__global__ void swiglu_quant_swz(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    uint8_t* __restrict__ yq,
    uint32_t* __restrict__ ys,
    int dim, int nt, int nktile, int kdr
) {
    const int t = blockIdx.x;
    const int r = t & 127, tb = t >> 7;
    const int n4 = dim / 4;
    const int rounds = (n4 + blockDim.x - 1) / blockDim.x;
    const int swizzle_x = (r >> 2) & 7;
    for (int rd = 0; rd < rounds; rd++) {
        const int f = rd * blockDim.x + threadIdx.x;
        const bool active = t < nt && f < n4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4* g4 = reinterpret_cast<const float4*>(
                gate + (size_t)t * dim);
            const float4* u4 = reinterpret_cast<const float4*>(
                up + (size_t)t * dim);
            float4 gv = g4[f];
            float4 uv = u4[f];
            v0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
            v1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
            v2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
            v3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
            float4* o4 = reinterpret_cast<float4*>(dst + (size_t)t * dim);
            o4[f] = make_float4(v0, v1, v2, v3);
        }
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float dsc = am / 127.0f;
        const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
        const int q0 = max(-128, min(127, int(rintf(v0 * di))));
        const int q1 = max(-128, min(127, int(rintf(v1 * di))));
        const int q2 = max(-128, min(127, int(rintf(v2 * di))));
        const int q3 = max(-128, min(127, int(rintf(v3 * di))));
        if (f < n4) {
            const uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                             | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                             | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                             | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            const int u = f & 7;
            const int c = f >> 3;
            const int kt = c / kdr, kd = c % kdr;
            const size_t qbase = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32
                               + (size_t)(kd * 128 + (r & ~3)) * 32;
            const int sw = ((((r & 3) << 1) + (u >> 2)) ^ swizzle_x);
            *reinterpret_cast<uint32_t*>(yq + qbase + (size_t)sw * 16
                                         + (size_t)(u & 3) * 4) = p;
            if (u == 0) {
                const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                                  + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                                  + ((r >> 3) & 1);
                ys[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
            }
        }
    }
}

// #1006: skip-write counterpart of swiglu_quant_swz; see rms_norm_quant_swz_nw.
__global__ void swiglu_quant_swz_nw(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint8_t* __restrict__ yq,
    uint32_t* __restrict__ ys,
    int dim, int nt, int nktile, int kdr
) {
    const int t = blockIdx.x;
    const int r = t & 127, tb = t >> 7;
    const int n4 = dim / 4;
    const int rounds = (n4 + blockDim.x - 1) / blockDim.x;
    const int swizzle_x = (r >> 2) & 7;
    for (int rd = 0; rd < rounds; rd++) {
        const int f = rd * blockDim.x + threadIdx.x;
        const bool active = t < nt && f < n4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4* g4 = reinterpret_cast<const float4*>(
                gate + (size_t)t * dim);
            const float4* u4 = reinterpret_cast<const float4*>(
                up + (size_t)t * dim);
            float4 gv = g4[f];
            float4 uv = u4[f];
            v0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
            v1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
            v2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
            v3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
        }
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float dsc = am / 127.0f;
        const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
        const int q0 = max(-128, min(127, int(rintf(v0 * di))));
        const int q1 = max(-128, min(127, int(rintf(v1 * di))));
        const int q2 = max(-128, min(127, int(rintf(v2 * di))));
        const int q3 = max(-128, min(127, int(rintf(v3 * di))));
        if (f < n4) {
            const uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                             | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                             | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                             | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            const int u = f & 7;
            const int c = f >> 3;
            const int kt = c / kdr, kd = c % kdr;
            const size_t qbase = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32
                               + (size_t)(kd * 128 + (r & ~3)) * 32;
            const int sw = ((((r & 3) << 1) + (u >> 2)) ^ swizzle_x);
            *reinterpret_cast<uint32_t*>(yq + qbase + (size_t)sw * 16
                                         + (size_t)(u & 3) * 4) = p;
            if (u == 0) {
                const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                                  + (size_t)(kd * 128 + (r >> 4) * 8 + (r & 7)) * 2
                                  + ((r >> 3) & 1);
                ys[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
            }
        }
    }
}
extern "C" {

void launch_quantize_q8_0_pad40(
    const float* x, uint8_t* y, int dim, int nt, cudaStream_t stream, int cm
) {
    int nb = dim / 32;
    long long total = (long long)nt * nb;
    int block = 256;
    long long grid = (total + block - 1) / block;
    if (grid > 2147483647LL) grid = 2147483647LL;
    minfer_launch_prelude("launch:quantize_q8_0_pad40", "quantize_q8_0_pad40");
    quantize_q8_0_pad40<<<(int)grid, minfer_launch_block("launch:quantize_q8_0_pad40", block), 0, stream>>>(x, y, dim, nt, cm);
    minfer_launch_ok("launch:quantize_q8_0_pad40", "quantize_q8_0_pad40");
}

void launch_quantize_q8_0_a_swz(
    const float* x, uint8_t* yq, uint32_t* ys,
    int dim, int nt, int ntb, int nktile, int kdr, cudaStream_t stream
) {
    long long total = (long long)ntb * 128 * (long long)nktile * kdr;
    int block = 256;
    long long grid = (total + block - 1) / block;
    if (grid > 2147483647LL) grid = 2147483647LL;
    minfer_launch_prelude("launch:quantize_q8_0_a_swz", "quantize_q8_0_a_swz");
    quantize_q8_0_a_swz<<<(int)grid, minfer_launch_block("launch:quantize_q8_0_a_swz", block), 0, stream>>>(x, yq, ys, dim, nt, ntb, nktile, kdr);
    minfer_launch_ok("launch:quantize_q8_0_a_swz", "quantize_q8_0_a_swz");
}

void launch_quantize_q8_0_pad36(
    const float* x, uint8_t* y, int dim, int nt, cudaStream_t stream, int cm
) {
    int nb = dim / 32;
    long long total = (long long)nt * nb;
    int block = 256;
    long long grid = (total + block - 1) / block;
    if (grid > 2147483647LL) grid = 2147483647LL;
    minfer_launch_prelude("launch:quantize_q8_0_pad36", "quantize_q8_0_pad36");
    quantize_q8_0_pad36<<<(int)grid, minfer_launch_block("launch:quantize_q8_0_pad36", block), 0, stream>>>(x, y, dim, nt, cm);
    minfer_launch_ok("launch:quantize_q8_0_pad36", "quantize_q8_0_pad36");
}

void launch_quantize_q8_0_pad40_t(
    const float* x, uint8_t* yqs, uint8_t* ysda,
    int dim, int nt, int nchunk, int ntb, cudaStream_t stream
) {
    // #1068: raw NB-BT stages K in 8-chunk k-tiles; pad the plane to that
    // tile so a non-256 tail shape gets a zero-filled last tile.
    const int nchunk_pad = (nchunk + 7) & ~7;
    long long total = (long long)ntb * MMQ_A_BLK * nchunk_pad;
    int block = 256;
    long long grid = (total + block - 1) / block;
    if (grid > 2147483647LL) grid = 2147483647LL;
    minfer_launch_prelude("launch:quantize_q8_0_pad40_t", "quantize_q8_0_pad40_t");
    quantize_q8_0_pad40_t<<<(int)grid, minfer_launch_block("launch:quantize_q8_0_pad40_t", block), 0, stream>>>(x, yqs, ysda, dim, nt, nchunk, nchunk_pad, ntb);
    minfer_launch_ok("launch:quantize_q8_0_pad40_t", "quantize_q8_0_pad40_t");
}

// r51: producer-fused rms_norm + pad40_t quantize (see the kernel comment).
// The grid covers the 64-PADDED token count so the padded tail rows are
// zero-filled exactly like the standalone quantize_q8_0_pad40_t prepass.
void launch_rms_norm_quant_f32_t(
    const float* x, const float* w, float* y,
    uint8_t* yqs, uint8_t* ysda,
    int d, float eps, int n, int nchunk, int nchunk_pad, int ntb, cudaStream_t stream
) {
    int grid = ntb * (MMQ_A_BLK / RMSQ_RPB);
    minfer_launch_prelude("launch:rms_norm_quant_f32_t", "rms_norm_quant_f32_t");
    rms_norm_quant_f32_t<<<grid, minfer_launch_block("launch:rms_norm_quant_f32_t", RMSQ_RPB * WARP), 0, stream>>>(
        x, w, y, yqs, ysda, d, eps, n, nchunk, nchunk_pad, ntb);
    minfer_launch_ok("launch:rms_norm_quant_f32_t", "rms_norm_quant_f32_t");
}

// r51: producer-fused swiglu + pad40_t quantize (see the kernel comment).
void launch_swiglu_quant_f32_t(
    const float* gate, const float* up, float* dst,
    uint8_t* yqs, uint8_t* ysda,
    int dim, int nt, int nchunk, int nchunk_pad, int ntb, cudaStream_t stream
) {
    minfer_launch_prelude("launch:swiglu_quant_f32_t", "swiglu_quant_f32_t");
    swiglu_quant_f32_t<<<ntb * MMQ_A_BLK, minfer_launch_block("launch:swiglu_quant_f32_t", 256), 0, stream>>>(
        gate, up, dst, yqs, ysda, dim, nt, nchunk, nchunk_pad, ntb);
    minfer_launch_ok("launch:swiglu_quant_f32_t", "swiglu_quant_f32_t");
}

// #1002: producer-fused q8_0 panel-A planes (see the kernels above).
void launch_rms_norm_quant_swz(
    const float* x, const float* w, float* y,
    uint8_t* yq, uint32_t* ys,
    int d, float eps, int n, int nktile, int kdr, cudaStream_t stream
) {
    int ntb = (n + 127) / 128;
    int grid = ntb * (128 / RMSQ_RPB);
    minfer_launch_prelude("launch:rms_norm_quant_swz", "rms_norm_quant_swz");
    rms_norm_quant_swz<<<grid, minfer_launch_block("launch:rms_norm_quant_swz", RMSQ_RPB * WARP), 0, stream>>>(
        x, w, y, yq, ys, d, eps, n, nktile, kdr);
    minfer_launch_ok("launch:rms_norm_quant_swz", "rms_norm_quant_swz");
}

void launch_swiglu_quant_swz(
    const float* gate, const float* up, float* dst,
    uint8_t* yq, uint32_t* ys,
    int dim, int nt, int nktile, int kdr, cudaStream_t stream
) {
    int ntb = (nt + 127) / 128;
    minfer_launch_prelude("launch:swiglu_quant_swz", "swiglu_quant_swz");
    swiglu_quant_swz<<<ntb * 128, minfer_launch_block("launch:swiglu_quant_swz", 256), 0, stream>>>(
        gate, up, dst, yq, ys, dim, nt, nktile, kdr);
    minfer_launch_ok("launch:swiglu_quant_swz", "swiglu_quant_swz");
}

// #1006: skip-write launchers for the q8_0 panel producers.
void launch_rms_norm_quant_swz_nw(
    const float* x, const float* w,
    uint8_t* yq, uint32_t* ys,
    int d, float eps, int n, int nktile, int kdr, cudaStream_t stream
) {
    int ntb = (n + 127) / 128;
    int grid = ntb * (128 / RMSQ_RPB);
    minfer_launch_prelude("launch:rms_norm_quant_swz_nw", "rms_norm_quant_swz_nw");
    rms_norm_quant_swz_nw<<<grid, minfer_launch_block("launch:rms_norm_quant_swz_nw", RMSQ_RPB * WARP), 0, stream>>>(
        x, w, yq, ys, d, eps, n, nktile, kdr);
    minfer_launch_ok("launch:rms_norm_quant_swz_nw", "rms_norm_quant_swz_nw");
}

void launch_swiglu_quant_swz_nw(
    const float* gate, const float* up,
    uint8_t* yq, uint32_t* ys,
    int dim, int nt, int nktile, int kdr, cudaStream_t stream
) {
    int ntb = (nt + 127) / 128;
    minfer_launch_prelude("launch:swiglu_quant_swz_nw", "swiglu_quant_swz_nw");
    swiglu_quant_swz_nw<<<ntb * 128, minfer_launch_block("launch:swiglu_quant_swz_nw", 256), 0, stream>>>(
        gate, up, yq, ys, dim, nt, nktile, kdr);
    minfer_launch_ok("launch:swiglu_quant_swz_nw", "swiglu_quant_swz_nw");
}
}

// #1090: dual-plane mixed producer. One RMSNorm pass writes BOTH the
// transposed pad40_t plane (for legacy q/k raw-NB consumers) and the Q8_0
// panel swz plane (for the Q8_0 v consumer), optionally skipping the f32
// output (SKIP_F32=true, legal only inside the strict mixed producer window
// where every consumer reads one of the two planes). The quantized values are
// shared between the two layouts: one 8-lane group owns one 32-value chunk,
// emits the same q bytes / dsc as quantize_q8_0_pad40_t and
// quantize_q8_0_a_swz, and writes both swizzles plus the pad40 d|ssum scale.
// Every padded row/chunk is zero-filled exactly like the standalone prepasses;
// the 128-token swz grid can cover rows beyond the 64-token pad40 plane, so
// pad40 writes are guarded by `row < ntb64 * 64`.
template <bool SKIP_F32>
__global__ void rms_norm_quant_dual_f32_t(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint8_t* __restrict__ yqs,     // pad40_t [ntb64][nchunk_pad][2048]
    uint8_t* __restrict__ ysda,    // pad40_t [ntb64][nchunk_pad][256]
    uint8_t* __restrict__ yq_swz,  // panel swz [ntb128][nktile][kdr][128][32]
    uint32_t* __restrict__ ys_swz, // panel swz [ntb128][nktile][kdr][128][2]
    int d, float eps, int n, int nchunk, int nchunk_pad, int ntb64,
    int nktile, int kdr
) {
    const int row = blockIdx.x * RMSQ_RPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & (WARP - 1);
    const int u = lane & 7;
    const int nb = nchunk;
    const int chunks = nktile * kdr;
    const int total_chunks = chunks > nchunk_pad ? chunks : nchunk_pad;
    const int r64 = row & (MMQ_A_BLK - 1);
    const int tb64 = row >> 6;
    const int r128 = row & 127;
    const int tb128 = row >> 7;
    const int swizzle_x = (r128 >> 2) & 7;
    const bool pad_ok = row < ntb64 * MMQ_A_BLK;
    const int t4 = r64 & 3, grp = r64 & ~3, xswz = (r64 >> 2) & 7;
    const int g = r64 >> 4, t15 = r64 & 15, qq = t15 & 7, h15 = t15 >> 3;
    const int rg = g >> 1, gsel = g & 1;
    const int pad_off = (((t4 * 2 + (u >> 2)) ^ xswz) << 4) + (u & 3) * 4;

    if (row >= n) {
        // Zero-fill padded rows in both planes, exactly like the two standalone
        // prepasses (pad40 rows cover ntb64*64; swz rows cover ntb128*128).
        for (int k = 0; k < total_chunks / 4; k++) {
            const int c = k * 4 + (lane >> 3);
            if (c < chunks) {
                const int kt = c / kdr, kd = c % kdr;
                const size_t qbase_swz = ((size_t)tb128 * nktile + kt) * (size_t)kdr * 128 * 32
                                       + (size_t)(kd * 128 + (r128 & ~3)) * 32;
                const int sw = ((((r128 & 3) << 1) + (u >> 2)) ^ swizzle_x);
                *reinterpret_cast<uint32_t*>(yq_swz + qbase_swz + (size_t)sw * 16
                                             + (size_t)(u & 3) * 4) = 0;
                if (u == 0) {
                    const size_t sidx = ((size_t)tb128 * nktile + kt) * (size_t)kdr * 128 * 2
                                      + (size_t)(kd * 128 + (r128 >> 4) * 8 + (r128 & 7)) * 2
                                      + ((r128 >> 3) & 1);
                    ys_swz[sidx] = 0;
                }
            }
            if (pad_ok && c < nchunk_pad) {
                const size_t qbase = ((size_t)tb64 * nchunk_pad + c) * MMQ_A_QASZ + grp * 32;
                *reinterpret_cast<uint32_t*>(yqs + qbase + pad_off) = 0;
                if (u == 0) {
                    const size_t sbase = ((size_t)tb64 * nchunk_pad + c) * MMQ_A_SDASZ
                                       + (rg * 32 + qq * 4 + gsel * 2 + h15) * 4;
                    *reinterpret_cast<uint32_t*>(ysda + sbase) = 0;
                }
            }
        }
        return;
    }

    // Phase 1: RMSNorm scale (same lane mapping and accumulation order as
    // rms_norm_quant_swz / rms_norm_quant_f32_t; y is bit-identical).
    const int d4 = d / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * d);
    float ss = 0.0f;
    for (int i = lane; i < d4; i += WARP) {
        const float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum(ss);
    const float scale = rsqrtf(ss / (float)d + eps);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + (size_t)row * d);

    // Phase 2: one 8-lane group per 32-value chunk; emit both planes.
    for (int k = 0; k < total_chunks / 4; k++) {
        const int c = k * 4 + (lane >> 3);
        const int i = k * WARP + lane;
        const bool valid = c < nb;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            v0 = xv.x * scale * wv.x;
            v1 = xv.y * scale * wv.y;
            v2 = xv.z * scale * wv.z;
            v3 = xv.w * scale * wv.w;
            if (!SKIP_F32) {
                y4[i] = make_float4(v0, v1, v2, v3);
            }
        }
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float dsc = am / 127.0f;
        const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
        const int q0 = max(-128, min(127, int(rintf(v0 * di))));
        const int q1 = max(-128, min(127, int(rintf(v1 * di))));
        const int q2 = max(-128, min(127, int(rintf(v2 * di))));
        const int q3 = max(-128, min(127, int(rintf(v3 * di))));
        const uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                         | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                         | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                         | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        int ssum = q0 + q1 + q2 + q3;
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 4);
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 2);
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 1);

        if (c < chunks) {
            const int kt = c / kdr, kd = c % kdr;
            const size_t qbase_swz = ((size_t)tb128 * nktile + kt) * (size_t)kdr * 128 * 32
                                   + (size_t)(kd * 128 + (r128 & ~3)) * 32;
            const int sw = ((((r128 & 3) << 1) + (u >> 2)) ^ swizzle_x);
            *reinterpret_cast<uint32_t*>(yq_swz + qbase_swz + (size_t)sw * 16
                                         + (size_t)(u & 3) * 4) = p;
            if (u == 0) {
                const size_t sidx = ((size_t)tb128 * nktile + kt) * (size_t)kdr * 128 * 2
                                  + (size_t)(kd * 128 + (r128 >> 4) * 8 + (r128 & 7)) * 2
                                  + ((r128 >> 3) & 1);
                ys_swz[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
            }
        }
        if (pad_ok && c < nchunk_pad) {
            const size_t qbase = ((size_t)tb64 * nchunk_pad + c) * MMQ_A_QASZ + grp * 32;
            *reinterpret_cast<uint32_t*>(yqs + qbase + pad_off) = p;
            if (u == 0) {
                const size_t sbase = ((size_t)tb64 * nchunk_pad + c) * MMQ_A_SDASZ
                                   + (rg * 32 + qq * 4 + gsel * 2 + h15) * 4;
                __half dh = __float2half(dsc);
                uint16_t dbits = *reinterpret_cast<uint16_t*>(&dh);
                *reinterpret_cast<uint32_t*>(ysda + sbase) =
                    (uint32_t)dbits | ((uint32_t)(uint16_t)ssum << 16);
            }
        }
    }
}

extern "C" {

void launch_rms_norm_quant_dual_f32_t(
    const float* x, const float* w, float* y,
    uint8_t* yqs, uint8_t* ysda, uint8_t* yq_swz, uint32_t* ys_swz,
    int d, float eps, int n, int nchunk, int nchunk_pad, int ntb64,
    int nktile, int kdr, cudaStream_t stream
) {
    int ntb = (n + 127) / 128;
    int grid = ntb * (128 / RMSQ_RPB);
    minfer_launch_prelude("launch:rms_norm_quant_dual_f32_t", "rms_norm_quant_dual_f32_t");
    rms_norm_quant_dual_f32_t<false><<<grid, minfer_launch_block("launch:rms_norm_quant_dual_f32_t", RMSQ_RPB * WARP), 0, stream>>>(
        x, w, y, yqs, ysda, yq_swz, ys_swz, d, eps, n, nchunk, nchunk_pad, ntb64, nktile, kdr);
    minfer_launch_ok("launch:rms_norm_quant_dual_f32_t", "rms_norm_quant_dual_f32_t");
}

void launch_rms_norm_quant_dual_nw_f32_t(
    const float* x, const float* w, float* y,
    uint8_t* yqs, uint8_t* ysda, uint8_t* yq_swz, uint32_t* ys_swz,
    int d, float eps, int n, int nchunk, int nchunk_pad, int ntb64,
    int nktile, int kdr, cudaStream_t stream
) {
    int ntb = (n + 127) / 128;
    int grid = ntb * (128 / RMSQ_RPB);
    minfer_launch_prelude("launch:rms_norm_quant_dual_nw_f32_t", "rms_norm_quant_dual_nw_f32_t");
    rms_norm_quant_dual_f32_t<true><<<grid, minfer_launch_block("launch:rms_norm_quant_dual_nw_f32_t", RMSQ_RPB * WARP), 0, stream>>>(
        x, w, y, yqs, ysda, yq_swz, ys_swz, d, eps, n, nchunk, nchunk_pad, ntb64, nktile, kdr);
    minfer_launch_ok("launch:rms_norm_quant_dual_nw_f32_t", "rms_norm_quant_dual_nw_f32_t");
}
}

// ─── #223 pre-warm entry for this translation unit ───────────────────────────
// These kernels are plain `__global__` functions, but their module is loaded
// by the pre-warm, so the family keeps its own registration entry.
extern "C" void minfer_prewarm_mmvq_aquant_kernels(void) {
    cudaFuncAttributes a;
    MINFER_PREWARM_ONE(a, quantize_q8_0_pad40);
    MINFER_PREWARM_ONE(a, quantize_q8_0_pad40_t);
    MINFER_PREWARM_ONE(a, rms_norm_quant_swz_nw);
    MINFER_PREWARM_ONE(a, swiglu_quant_swz_nw);
    MINFER_PREWARM_ONE(a, (rms_norm_quant_dual_f32_t<false>));
    MINFER_PREWARM_ONE(a, (rms_norm_quant_dual_f32_t<true>));
}
