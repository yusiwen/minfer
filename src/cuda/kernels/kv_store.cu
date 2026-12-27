// src/cuda/kernels/kv_store.cu — CUDA kernel source for minfer (issue #263 step 2).
//
// Includes the shared declarations/helpers from `common.cuh`; the
// launchers below live in the translation unit that instantiates the
// kernels they launch (no `-rdc`, no cross-TU template reference).
#include "common.cuh"


// ─── KV cache store: scatter nt rows into persistent cache ───

__global__ void store_kv_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nkt, int nt,
    const int* positions
) {
    int t = blockIdx.x;
    int j = blockIdx.y;
    if (t >= nt || j >= nkt) return;
    dst[positions[t] * nkt + j] = src[t * nkt + j];
}

// 8b: f16 KV variant — stores f32 rows as half into the same persistent
// region viewed as half (2 bytes/elem); halves attention read bandwidth.
// P1: one thread converts 4 dims (float4 read -> 2x __half2 store). The
// original one-thread-per-element grid (nt x nkt of SINGLE-THREAD blocks)
// measured ~7 GB/s on the 7B @2K prefill (1.05 M blocks of 1 thread);
// this shape moves the same bytes with 128-thread blocks and vector loads.
// nkt is a multiple of 4 on every CUDA f16-KV path (nkt = nk * hd, hd % 4
// == 0 enforced by the dispatch); the scalar tail keeps odd shapes safe.
__global__ void store_kv_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int nkt, int nt,
    const int* positions
) {
    int t = blockIdx.x;
    int j = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (t >= nt || j >= nkt) return;
    int p = positions[t];
    if (j + 3 < nkt) {
        float4 v = *reinterpret_cast<const float4*>(src + (size_t)t * nkt + j);
        __half2* d = reinterpret_cast<__half2*>(dst + (size_t)p * nkt + j);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    } else {
        for (int i = j; i < nkt; i++)
            dst[(size_t)p * nkt + i] = __float2half(src[(size_t)t * nkt + i]);
    }
}

// Quantize ONE block (32 f32 values) into one packed Q8_0 block at `cell`.
// This is the single device-side statement of the C4 S2b quantizer — `d =
// amax/127` stored as an f16 with round-to-nearest-even and every quant
// `rintf(x/d)` clamped to the i8 range — shared by the KV store and, since #144
// item 1, the packed fused decode epilogue. `x` may live in registers or in
// global memory; the loop reads each element once.
__device__ __forceinline__ void q8_0_quantize_block(const float* x, unsigned char* cell) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q8_0_BLOCK_ELEMS; i++) amax = fmaxf(amax, fabsf(x[i]));
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    *reinterpret_cast<__half*>(cell) = __float2half_rn(d);
    signed char* q = reinterpret_cast<signed char*>(cell + 2);
    #pragma unroll
    for (int i = 0; i < Q8_0_BLOCK_ELEMS; i++) {
        float v = rintf(x[i] * id);
        v = fminf(127.0f, fmaxf(-128.0f, v));
        q[i] = (signed char)(int)v;
    }
}

// Warp form of `q8_0_quantize_block`: one lane per element of one 32-element
// block. `amax` is a max over the same 32 values, so the scale and every quant
// byte are identical to the serial form's; the caller must keep each 32-lane
// group inside one hardware warp (the epilogues start the K/V section on a
// 32-lane boundary for that reason).
__device__ __forceinline__ void q8_0_quantize_block_warp(
    float x, int lane, unsigned char* cell) {
    float amax = fabsf(x);
    #pragma unroll
    for (int off = Q8_0_BLOCK_ELEMS / 2; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    if (lane == 0) *reinterpret_cast<__half*>(cell) = __float2half_rn(d);
    float v = rintf(x * id);
    v = fminf(127.0f, fmaxf(-128.0f, v));
    reinterpret_cast<signed char*>(cell + 2)[lane] = (signed char)(int)v;
}

// C6: one rope pair's rotation — the SAME expression as `rope_f32` (neox
// pairing d <-> d + hd/2, one `freq = freq_scale / powf(freq_base, 2d/hd)` and
// one cosf/sinf per pair). Every fused decode epilogue calls this instead of
// restating the math, so the fused node and the unfused `Op::RoPE` kernel cannot
// drift: the Qwen3 gate compares the fused node against `Op::RoPE` +
// `Op::KvcacheStore` and would see any difference as a logit delta.
__device__ __forceinline__ float2 minfer_rope_pair(
    float x0, float x1, int d, int hd, int pos, float freq_base, float freq_scale,
    const RopeFreqs& freqs
) {
    float freq = minfer_rope_freq(freqs, d, hd, freq_base, freq_scale);
    float theta = pos * freq;
    float cs = cosf(theta), sn = sinf(theta);
    return minfer_rope_rotate(x0, x1, cs, sn);
}

// C4 S2b: quantize nt f32 rows into packed Q8_0 cells. One thread per
// (row, 32-element block); `row_bytes` is the packed cell's byte width
// (`KvFormat::Q8_0.row_bytes(nkt)` = ceil(nkt/32*34 / 4) * 4 words).
//
// The quantizer is the CPU's, step for step (`quants::quantize_row_q8_0_into`,
// whose aarch64 path is the scalar loop): `d = amax/127` stored as an f16 with
// round-to-nearest-even, and each quant `rintf(x/d)` clamped to the i8 range.
// `rintf` is round-to-nearest-even under the default rounding mode, which is the
// `round_ties_even` the CPU uses — so both backends write the same bytes for the
// same row, and a CPU/device Q8_0 comparison is a layout check, not a tolerance.
__global__ void store_kv_q8_0(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int nkt, int nt, size_t row_bytes,
    const int* positions
) {
    const int t = blockIdx.x;
    const int nblk = nkt / Q8_0_BLOCK_ELEMS;
    const int blk = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= nt || blk >= nblk) return;
    const int p = positions[t];
    const float* x = src + (size_t)t * nkt + (size_t)blk * Q8_0_BLOCK_ELEMS;
    q8_0_quantize_block(x, dst + (size_t)p * row_bytes + (size_t)blk * Q8_0_BLOCK_BYTES);
}

// ─── Fused decode QKV epilogue: bias-add + RoPE + KV-store (nt==1) ───
// D3-8: CUDA port of Metal's kernel_attn_bias_rope_store (G4 FusedQKV). One
// kernel replaces the 7-launch unfused chain (add_bias×3 + rope×2 +
// store_kv×2). q/k/v are POINTER-FORM section bases so one kernel serves
// both decode-QKV layer classes: the concat class (wq|wk|wv same ttype)
// points them INTO the concat matmul output (q=base, k=base+nqt,
// v=base+2*nkt) and the mixed-quant class (e.g. Q6_K attn_v, no concat
// matmul) points them at the three separate matmul outputs. Applies the
// per-section bias, RoPEs q and k IN PLACE, and stores k/v into the
// persistent KV regions. The rope math is VERBATIM rope_f32 (NEOX pairing
// (j, j+half), same freq/theta expression and cosf/sinf — bitwise-identical
// per-element results), the bias add is verbatim add_bias_f32 (same two
// operands, one add), and the store addresses/conversions are verbatim
// store_kv_f32 / store_kv_f16 (dst[pos * nkt + j]; __float2half is RN, the
// same conversion the unfused f16 store's scalar tail uses) — bit-identical
// outputs, fewer launches. Thread mapping (Metal's): one thread per
// (head, d < hd/2) rope pair for q and k, one thread per v element →
// grid = nqt/2 + nkt/2 + nkt. positions[0] is read device-side (nt==1; no
// host scalar crosses the launch — CUDA Graph capture/replay safe).
__global__ void attn_bias_rope_store_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const float* __restrict__ bias_q,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    float* __restrict__ kv_k,
    float* __restrict__ kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions,
    const int* cells,
    int kv_is_f16
) {
    const int half_dim = hd / 2;
    const int qpairs = nqt / 2;
    const int kpairs = nkt / 2;
    const int total = qpairs + kpairs + nkt;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= total) return;
    // C6: `positions[0]` is the token's index within its sequence (what RoPE
    // rotates by); `cells[0]` is the allocator-resolved KV row. They differ
    // whenever the run does not start at cell 0 (multi-slot server), so the
    // store below addresses rows by `row`, never by `pos`.
    const int pos = positions[0];
    const int row = cells[0];

    if (u < qpairs) {
        // q section: bias + rope in place (attention reads q at offset 0)
        const int head = u / half_dim;
        const int d    = u % half_dim;
        const int base = head * hd;
        const int j  = base + d;
        const int j2 = j + half_dim;
        const float2 r = minfer_rope_pair(
            q[j] + bias_q[j], q[j2] + bias_q[j2], d, hd, pos, freq_base, freq_scale, freqs);
        q[j]  = r.x;
        q[j2] = r.y;
    } else if (u < qpairs + kpairs) {
        // k section: bias + rope in place + store into the K region
        const int u2   = u - qpairs;
        const int head = u2 / half_dim;
        const int d    = u2 % half_dim;
        const int base = head * hd;
        const int j  = base + d;
        const int j2 = j + half_dim;
        const float2 r = minfer_rope_pair(
            k[j] + bias_k[j], k[j2] + bias_k[j2], d, hd, pos, freq_base, freq_scale, freqs);
        const float r0 = r.x;
        const float r1 = r.y;
        k[j]  = r0;
        k[j2] = r1;
        if (kv_is_f16) {
            ((__half*)kv_k)[(size_t)row * nkt + j]  = __float2half(r0);
            ((__half*)kv_k)[(size_t)row * nkt + j2] = __float2half(r1);
        } else {
            kv_k[(size_t)row * nkt + j]  = r0;
            kv_k[(size_t)row * nkt + j2] = r1;
        }
    } else {
        // v section: bias + store into the V region
        const int j = u - qpairs - kpairs;
        const float val = v[j] + bias_v[j];
        v[j] = val;
        if (kv_is_f16) {
            ((__half*)kv_v)[(size_t)row * nkt + j] = __float2half(val);
        } else {
            kv_v[(size_t)row * nkt + j] = val;
        }
    }
}

// ─── #144 item 1: the PACKED arm of the fused decode epilogue ────────────────
// The f32/f16 kernel above writes one K/V element per thread, which a packed
// cell cannot accept: a Q8_0 block's scale needs all 32 of its elements before
// any of them can be quantized. This arm keeps the same q section (bias + rope
// in place, one thread per pair) and re-maps the K and V sections to one thread
// per (head, 32-element block): the thread computes the block's 32 values
// itself and hands them to `q8_0_quantize_block`, the store's own quantizer, so
// the bytes it writes are the unfused chain's (`add_bias`+`rope`+`store_kv_q8_0`)
// verbatim.
//
// K's 32 roped values are computed from the *unroped* k row plus the rope pair
// partner (element d <-> d + hd/2 within the head, the neox pairing
// `attn_bias_rope_store_f32` uses). Neither K nor V is written back: both fused
// classes leave those buffers dead (attention reads the packed region) and a
// block-owning thread cannot write `k` in place without racing the thread that
// reads its pair partner. The observable output — the packed region's bytes — is
// the unfused chain's.
__global__ void attn_bias_rope_store_q8_0(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ bias_q,
    const float* __restrict__ bias_k,
    const float* __restrict__ bias_v,
    unsigned char* __restrict__ kv_k,
    unsigned char* __restrict__ kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions,
    const int* cells,
    size_t row_bytes
) {
    const int half_dim = hd / 2;
    const int qpairs = nqt / 2;
    const int kblks = nkt / Q8_0_BLOCK_ELEMS;
    // K/V blocks are quantized by one full warp each (32 lanes = 32 elements).
    // The section starts on a 32-lane boundary so every group is one hardware
    // warp; the lanes between `qpairs` and `kv_base` are padding.
    const int kv_base = (qpairs + Q8_0_BLOCK_ELEMS - 1) & ~(Q8_0_BLOCK_ELEMS - 1);
    const int total = kv_base + 2 * kblks * Q8_0_BLOCK_ELEMS;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= total) return;
    // C6: `positions[0]` is the rope angle's sequence-relative index and
    // `cells[0]` the allocator-resolved row the packed cell is written at.
    const int pos = positions[0];
    const int row = cells[0];

    if (u < qpairs) {
        // q section: bias + rope in place (verbatim attn_bias_rope_store_f32)
        const int head = u / half_dim;
        const int d    = u % half_dim;
        const int base = head * hd;
        const int j  = base + d;
        const int j2 = j + half_dim;
        const float2 r = minfer_rope_pair(
            q[j] + bias_q[j], q[j2] + bias_q[j2], d, hd, pos, freq_base, freq_scale, freqs);
        q[j]  = r.x;
        q[j2] = r.y;
    } else if (u >= kv_base) {
        // K/V: one warp per (head, 32-element block); the warp's max is the
        // block's amax and each lane writes its own quant byte.
        const int t = u - kv_base;
        const int lane = t % Q8_0_BLOCK_ELEMS;
        const int b = t / Q8_0_BLOCK_ELEMS;
        if (b < kblks) {
            const int blk = b % (hd / Q8_0_BLOCK_ELEMS);
            const int head = b / (hd / Q8_0_BLOCK_ELEMS);
            const int d = blk * Q8_0_BLOCK_ELEMS + lane;
            const int dd = (d < half_dim) ? d : d - half_dim;
            const int ja = head * hd + dd;
            const int jb = ja + half_dim;
            const float2 r = minfer_rope_pair(
                k[ja] + bias_k[ja], k[jb] + bias_k[jb], dd, hd, pos, freq_base, freq_scale, freqs);
            const float x = (d < half_dim) ? r.x : r.y;
            q8_0_quantize_block_warp(
                x, lane, kv_k + (size_t)row * row_bytes + (size_t)b * Q8_0_BLOCK_BYTES);
        } else {
            // V: bias + quantize; the V buffer itself stays dead.
            const int bb = b - kblks;
            const int base = bb * Q8_0_BLOCK_ELEMS;
            const float x = v[base + lane] + bias_v[base + lane];
            q8_0_quantize_block_warp(
                x, lane, kv_v + (size_t)row * row_bytes + (size_t)bb * Q8_0_BLOCK_BYTES);
        }
    }
}

// ─── Qwen3 (#200): the NO-BIAS arm of the fused decode epilogue ──────────────
// `Op::FusedQkvNorm` is Qwen3's decode QKV spine: one concat matmul
// (wq|wk|wv), the per-head Q/K RMSNorm, then the rope+store epilogue. Qwen3 has
// no attention biases, and the per-head norm is the `rms_norm_f32` kernel itself
// (two in-place launches at the q and k section bases, so the norm is bitwise
// the unfused `Op::QkNorm`'s), which leaves exactly the bias kernels minus the
// three adds: same thread mapping, same rope expression (`minfer_rope_pair`),
// same store addresses and conversions. The one observable difference against
// the unfused chain is therefore the *matmul grouping* (od_total rows in one
// launch vs three), which is why the Q8_0 gate pins greedy identity and a 1e-2
// logit bound rather than bit equality — the same contract Metal records.
__global__ void attn_rope_store_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    float* __restrict__ kv_k,
    float* __restrict__ kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions,
    const int* cells,
    int kv_is_f16
) {
    const int half_dim = hd / 2;
    const int qpairs = nqt / 2;
    const int kpairs = nkt / 2;
    const int total = qpairs + kpairs + nkt;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= total) return;
    // C6: `positions[0]` is the rope angle's sequence-relative index, `cells[0]`
    // the allocator-resolved KV row — they differ whenever the run does not start
    // at cell 0, and the store addresses by the row, never by the position.
    const int pos = positions[0];
    const int row = cells[0];

    if (u < qpairs) {
        // q section: rope in place (the norm already ran)
        const int head = u / half_dim;
        const int d    = u % half_dim;
        const int base = head * hd;
        const int j  = base + d;
        const int j2 = j + half_dim;
        const float2 r = minfer_rope_pair(q[j], q[j2], d, hd, pos, freq_base, freq_scale, freqs);
        q[j]  = r.x;
        q[j2] = r.y;
    } else if (u < qpairs + kpairs) {
        // k section: rope + store into the K region
        const int u2   = u - qpairs;
        const int head = u2 / half_dim;
        const int d    = u2 % half_dim;
        const int base = head * hd;
        const int j  = base + d;
        const int j2 = j + half_dim;
        const float2 r = minfer_rope_pair(k[j], k[j2], d, hd, pos, freq_base, freq_scale, freqs);
        k[j]  = r.x;
        k[j2] = r.y;
        if (kv_is_f16) {
            ((__half*)kv_k)[(size_t)row * nkt + j]  = __float2half(r.x);
            ((__half*)kv_k)[(size_t)row * nkt + j2] = __float2half(r.y);
        } else {
            kv_k[(size_t)row * nkt + j]  = r.x;
            kv_k[(size_t)row * nkt + j2] = r.y;
        }
    } else {
        // v section: store into the V region
        const int j = u - qpairs - kpairs;
        if (kv_is_f16) {
            ((__half*)kv_v)[(size_t)row * nkt + j] = __float2half(v[j]);
        } else {
            kv_v[(size_t)row * nkt + j] = v[j];
        }
    }
}

// The packed arm of the no-bias epilogue: K and V become whole Q8_0 blocks, the
// same remapping `attn_bias_rope_store_q8_0` makes (one thread per (head, block)
// for K, one per V block). Neither K nor V is written back — a block-owning
// thread cannot write the buffer the pair partner reads — and both sections feed
// `q8_0_quantize_block`, the store's own quantizer, so the packed bytes are the
// unfused `rope` + `store_kv_q8_0` chain's.
__global__ void attn_rope_store_q8_0(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    unsigned char* __restrict__ kv_k,
    unsigned char* __restrict__ kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions,
    const int* cells,
    size_t row_bytes
) {
    const int half_dim = hd / 2;
    const int qpairs = nqt / 2;
    const int kblks = nkt / Q8_0_BLOCK_ELEMS;
    const int kv_base = (qpairs + Q8_0_BLOCK_ELEMS - 1) & ~(Q8_0_BLOCK_ELEMS - 1);
    const int total = kv_base + 2 * kblks * Q8_0_BLOCK_ELEMS;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= total) return;
    const int pos = positions[0];
    const int row = cells[0];

    if (u < qpairs) {
        // q section: rope in place (verbatim attn_rope_store_f32)
        const int head = u / half_dim;
        const int d    = u % half_dim;
        const int base = head * hd;
        const int j  = base + d;
        const int j2 = j + half_dim;
        const float2 r = minfer_rope_pair(q[j], q[j2], d, hd, pos, freq_base, freq_scale, freqs);
        q[j]  = r.x;
        q[j2] = r.y;
    } else if (u >= kv_base) {
        const int t = u - kv_base;
        const int lane = t % Q8_0_BLOCK_ELEMS;
        const int b = t / Q8_0_BLOCK_ELEMS;
        if (b < kblks) {
            const int blk = b % (hd / Q8_0_BLOCK_ELEMS);
            const int head = b / (hd / Q8_0_BLOCK_ELEMS);
            const int d = blk * Q8_0_BLOCK_ELEMS + lane;
            const int dd = (d < half_dim) ? d : d - half_dim;
            const int ja = head * hd + dd;
            const int jb = ja + half_dim;
            const float2 r = minfer_rope_pair(k[ja], k[jb], dd, hd, pos, freq_base, freq_scale, freqs);
            const float x = (d < half_dim) ? r.x : r.y;
            q8_0_quantize_block_warp(
                x, lane, kv_k + (size_t)row * row_bytes + (size_t)b * Q8_0_BLOCK_BYTES);
        } else {
            const int bb = b - kblks;
            const int base = bb * Q8_0_BLOCK_ELEMS;
            const float x = v[base + lane];
            q8_0_quantize_block_warp(
                x, lane, kv_v + (size_t)row * row_bytes + (size_t)bb * Q8_0_BLOCK_BYTES);
        }
    }
}

// One warp per packed K/V block: `kv_base` is the 32-lane-aligned start of the
// K/V section, so every block's 32 threads are one hardware warp.
static inline int q8_0_epilogue_total(int nqt, int nkt) {
    const int qpairs = nqt / 2;
    const int kv_base = (qpairs + Q8_0_BLOCK_ELEMS - 1) & ~(Q8_0_BLOCK_ELEMS - 1);
    return kv_base + 2 * (nkt / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_ELEMS;
}

// ─── #1109: Qwen3 mixed-quant decode epilogue ────────────────────────────────
// Qwen3-0.6B Q4_K_M (q4_K q/k + q6_K v) cannot share one concat matmul, so the
// CUDA backend runs the three separate matmuls into the q|k|v sections of the
// FusedQkvNorm output buffer and then this ONE kernel applies what the unfused
// chain did in two qk_norm + two rope_f32 + two store_kv launches. The
// arithmetic is the unfused chain's, verbatim: the per-head RMSNorm is the
// `rms_norm_f32` body through the shared helpers in common.cuh (one warp per
// head, same float4 mapping, reduction tree, `rsqrtf(ss/d + eps)` and
// `x * scale * w`), the rope is `minfer_rope_pair` (same `rope_f32` source), and
// the store addresses/conversions are `store_kv_f32`/`store_kv_f16`'s at
// `cells[0]` (C6). The q section is roped IN PLACE (attention reads it at
// offset 0); K and V are not written back — the persistent regions are their
// only readers — so the observable bytes are the unfused chain's.
//
// Thread mapping: one warp per q head and per k head (the per-head RMSNorm
// reduction needs the whole head in one warp), then one warp per 32 V elements.
// A fixed 256-thread block keeps the grid a pure function of the shapes, and
// `positions[0]` / `cells[0]` are read device-side (nt==1) — CUDA Graph
// capture/replay safe.
__global__ void attn_norm_rope_store_f32(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ kv_k,
    float* __restrict__ kv_v,
    int nqt, int nkt, int hd, float eps,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions,
    const int* cells,
    int kv_is_f16
) {
    const int half_dim = hd / 2;
    const int q_heads = nqt / hd;
    const int k_heads = nkt / hd;
    const int v_warps = (nkt + WARP - 1) / WARP;
    const int total_warps = q_heads + k_heads + v_warps;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= total_warps) return;
    const int lane = threadIdx.x & (WARP - 1);
    // C6: `positions[0]` is the rope angle's sequence-relative index, `cells[0]`
    // the allocator-resolved KV row (they differ when the run does not start at
    // cell 0, so the stores address by `row`, never by `pos`).
    const int pos = positions[0];
    const int row = cells[0];

    if (warp < q_heads) {
        // q head: per-head RMSNorm then rope in place. The scale reduction reads
        // the whole raw head, so every lane must finish those loads before any
        // lane writes q; the reduction's `__shfl_xor_sync` already synchronizes
        // the warp and `__syncwarp()` keeps the in-place write ordered.
        const int head = warp;
        const float scale =
            minfer_rms_norm_scale(q + (size_t)head * hd, hd, eps, lane);
        __syncwarp();
        for (int p = lane; p < half_dim; p += WARP) {
            const int j = head * hd + p;
            const int j2 = j + half_dim;
            const float x0 =
                minfer_rms_norm_apply(q[j], scale, q_norm[p]);
            const float x1 =
                minfer_rms_norm_apply(q[j2], scale, q_norm[p + half_dim]);
            const float2 r = minfer_rope_pair(
                x0, x1, p, hd, pos, freq_base, freq_scale, freqs);
            q[j] = r.x;
            q[j2] = r.y;
        }
    } else if (warp < q_heads + k_heads) {
        // k head: per-head RMSNorm, rope and store to the K region. K is not
        // written back (the unfused chain's K buffer is dead once stored).
        const int head = warp - q_heads;
        const float scale =
            minfer_rms_norm_scale(k + (size_t)head * hd, hd, eps, lane);
        for (int p = lane; p < half_dim; p += WARP) {
            const int j = head * hd + p;
            const int j2 = j + half_dim;
            const float x0 =
                minfer_rms_norm_apply(k[j], scale, k_norm[p]);
            const float x1 =
                minfer_rms_norm_apply(k[j2], scale, k_norm[p + half_dim]);
            const float2 r = minfer_rope_pair(
                x0, x1, p, hd, pos, freq_base, freq_scale, freqs);
            if (kv_is_f16) {
                ((__half*)kv_k)[(size_t)row * nkt + j]  = __float2half(r.x);
                ((__half*)kv_k)[(size_t)row * nkt + j2] = __float2half(r.y);
            } else {
                kv_k[(size_t)row * nkt + j]  = r.x;
                kv_k[(size_t)row * nkt + j2] = r.y;
            }
        }
    } else {
        // v: no norm, no rope — one element per lane.
        const int j = (warp - q_heads - k_heads) * WARP + lane;
        if (j >= nkt) return;
        if (kv_is_f16) {
            ((__half*)kv_v)[(size_t)row * nkt + j] = __float2half(v[j]);
        } else {
            kv_v[(size_t)row * nkt + j] = v[j];
        }
    }
}

extern "C" {

void launch_store_kv_f32(
    const float* src, float* dst, int nkt, int nt,
    const int* positions, cudaStream_t stream
) {
    dim3 grid(nt, nkt, 1);
    minfer_launch_prelude("launch:store_kv_f32", "store_kv_f32");
    store_kv_f32<<<grid, minfer_launch_block("launch:store_kv_f32", dim3(1, 1, 1)), 0, stream>>>(src, dst, nkt, nt, positions);
    minfer_launch_ok("launch:store_kv_f32", "store_kv_f32");
}

void launch_store_kv_f16(
    const float* src, void* dst, int nkt, int nt,
    const int* positions, cudaStream_t stream
) {
    dim3 block(128, 1, 1);
    dim3 grid(nt, (nkt / 4 + 127) / 128, 1);
    minfer_launch_prelude("launch:store_kv_f16", "store_kv_f16");
    store_kv_f16<<<grid, minfer_launch_block("launch:store_kv_f16", block), 0, stream>>>(src, (__half*)dst, nkt, nt, positions);
    minfer_launch_ok("launch:store_kv_f16", "store_kv_f16");
}

// C4 S2b: the packed store. One thread per (row, 32-element block); `row_bytes`
// is the packed cell's byte width, which the host takes from
// `KvFormat::Q8_0.row_bytes(nkt)`. `nkt` must be a multiple of 32 — `ensure_kv`'s
// `check_width` is what refuses anything else, so the grid arithmetic is exact.
void launch_store_kv_q8_0(
    const float* src, void* dst, int nkt, int nt, size_t row_bytes,
    const int* positions, cudaStream_t stream
) {
    const int nblk = nkt / Q8_0_BLOCK_ELEMS;
    dim3 block(64, 1, 1);
    dim3 grid(nt, (nblk + 63) / 64, 1);
    minfer_launch_prelude("launch:store_kv_q8_0", "store_kv_q8_0");
    store_kv_q8_0<<<grid, minfer_launch_block("launch:store_kv_q8_0", block), 0, stream>>>(
        src, (unsigned char*)dst, nkt, nt, row_bytes, positions);
    minfer_launch_ok("launch:store_kv_q8_0", "store_kv_q8_0");
}

// D3-8: fused decode QKV epilogue launcher — 256-thread blocks over the
// flat (nqt/2 + nkt/2 + nkt) thread mapping (Metal's dispatch_1d shape).
// C4 S2b: F32/F16 only. A packed cache never builds the fused epilogue (the
// builders' `layer_gpu` gate gains `&& !packed`), and the host wrapper refuses
// `layout == Q8_0` loudly rather than let the per-element store address a packed
// cell it has no whole block to quantize.
void launch_attn_bias_rope_store(
    float* q, float* k, float* v,
    const void* bias_q, const void* bias_k, const void* bias_v,
    void* kv_k, void* kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions, const int* cells, int kv_is_f16,
    cudaStream_t stream
) {
    const int total = nqt / 2 + nkt / 2 + nkt;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    minfer_launch_prelude("launch:attn_bias_rope_store", "attn_bias_rope_store_f32");
    attn_bias_rope_store_f32<<<grid, minfer_launch_block("launch:attn_bias_rope_store", block), 0, stream>>>(
        q, k, v,
        (const float*)bias_q, (const float*)bias_k, (const float*)bias_v,
        (float*)kv_k, (float*)kv_v,
        nqt, nkt, hd, freq_base, freq_scale, freqs, positions, cells, kv_is_f16);
    minfer_launch_ok("launch:attn_bias_rope_store", "attn_bias_rope_store_f32");
}

// #144 item 1: the packed arm's launcher. Same 256-thread blocks over the
// (nqt/2 qpairs + nkt/32 K blocks + nkt/32 V blocks) thread mapping; `row_bytes`
// is the packed cell's byte width, the same number `store_kv_q8_0` is given.
void launch_attn_bias_rope_store_q8_0(
    float* q, const float* k, const float* v,
    const void* bias_q, const void* bias_k, const void* bias_v,
    void* kv_k, void* kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions, const int* cells, size_t row_bytes,
    cudaStream_t stream
) {
    const int total = q8_0_epilogue_total(nqt, nkt);
    const int block = 256;
    const int grid = (total + block - 1) / block;
    minfer_launch_prelude("launch:attn_bias_rope_store_q8_0", "attn_bias_rope_store_q8_0");
    attn_bias_rope_store_q8_0<<<grid, minfer_launch_block("launch:attn_bias_rope_store_q8_0", block), 0, stream>>>(
        q, k, v,
        (const float*)bias_q, (const float*)bias_k, (const float*)bias_v,
        (unsigned char*)kv_k, (unsigned char*)kv_v,
        nqt, nkt, hd, freq_base, freq_scale, freqs, positions, cells, row_bytes);
    minfer_launch_ok("launch:attn_bias_rope_store_q8_0", "attn_bias_rope_store_q8_0");
}

// #200: the Qwen3 no-bias epilogue launchers. Same 256-thread flat mapping as
// the bias arms (`nqt/2 + nkt/2 + nkt` for f32/f16, `nqt/2 + 2*(nkt/32)` for the
// packed arm); the per-head Q/K norm is two `rms_norm_f32` launches the caller
// issues first, in place at the section bases.
void launch_attn_rope_store(
    float* q, float* k, float* v,
    void* kv_k, void* kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions, const int* cells, int kv_is_f16,
    cudaStream_t stream
) {
    const int total = nqt / 2 + nkt / 2 + nkt;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    minfer_launch_prelude("launch:attn_rope_store", "attn_rope_store_f32");
    attn_rope_store_f32<<<grid, minfer_launch_block("launch:attn_rope_store", block), 0, stream>>>(
        q, k, v, (float*)kv_k, (float*)kv_v,
        nqt, nkt, hd, freq_base, freq_scale, freqs, positions, cells, kv_is_f16);
    minfer_launch_ok("launch:attn_rope_store", "attn_rope_store_f32");
}

void launch_attn_rope_store_q8_0(
    float* q, const float* k, const float* v,
    void* kv_k, void* kv_v,
    int nqt, int nkt, int hd,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions, const int* cells, size_t row_bytes,
    cudaStream_t stream
) {
    const int total = q8_0_epilogue_total(nqt, nkt);
    const int block = 256;
    const int grid = (total + block - 1) / block;
    minfer_launch_prelude("launch:attn_rope_store_q8_0", "attn_rope_store_q8_0");
    attn_rope_store_q8_0<<<grid, minfer_launch_block("launch:attn_rope_store_q8_0", block), 0, stream>>>(
        q, k, v, (unsigned char*)kv_k, (unsigned char*)kv_v,
        nqt, nkt, hd, freq_base, freq_scale, freqs, positions, cells, row_bytes);
    minfer_launch_ok("launch:attn_rope_store_q8_0", "attn_rope_store_q8_0");
}

// #1109: the mixed-quant Qwen3 epilogue launcher. One warp per q head, per k
// head and per 32 V elements, packed eight warps to a 256-thread block; the
// grid is a pure function of (nqt, nkt, hd), so capture/replay is valid.
void launch_attn_norm_rope_store(
    float* q, const float* k, const float* v,
    const void* q_norm, const void* k_norm,
    void* kv_k, void* kv_v,
    int nqt, int nkt, int hd, float eps,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions, const int* cells, int kv_is_f16,
    cudaStream_t stream
) {
    const int warps = nqt / hd + nkt / hd + (nkt + WARP - 1) / WARP;
    const int block = 256;
    const int warps_per_block = block / WARP;
    const int grid = (warps + warps_per_block - 1) / warps_per_block;
    minfer_launch_prelude("launch:attn_norm_rope_store", "attn_norm_rope_store_f32");
    attn_norm_rope_store_f32<<<grid, minfer_launch_block("launch:attn_norm_rope_store", block), 0, stream>>>(
        q, k, v, (const float*)q_norm, (const float*)k_norm,
        (float*)kv_k, (float*)kv_v,
        nqt, nkt, hd, eps, freq_base, freq_scale, freqs, positions, cells, kv_is_f16);
    minfer_launch_ok("launch:attn_norm_rope_store", "attn_norm_rope_store_f32");
}
}

// ─── C3/C7b: move KV rows within one arena (arena compaction) ───────────────
// One block walks the rows one at a time with a barrier between them, **in the
// direction the overlap requires**: ascending when the run slides down, descending
// when it slides up (C7b, where growing a run pushes the runs above it up). Either
// way the row a write could clobber has already been copied. Overlapping is the
// normal case — a compaction slides a run into the gap next to it — and
// `cudaMemcpyAsync` device-to-device is documented undefined for overlapping
// ranges, which is exactly why this is a kernel and not a memcpy: no staging
// buffer, no second pass.
__global__ void kv_move_rows(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int dst_row, int src_row, int rows, int elems
) {
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const bool down = dst_row <= src_row;
    for (int k = 0; k < rows; k++) {
        const int r = down ? k : (rows - 1 - k);
        const float* s = src + ((size_t)src_row + (size_t)r) * (size_t)elems;
        float* d = dst + ((size_t)dst_row + (size_t)r) * (size_t)elems;
        for (int i = tid; i < elems; i += nth) d[i] = s[i];
        // Every thread must finish this row before any thread touches the next one:
        // a later write can land on a row that is still being read.
        __syncthreads();
    }
}

// Returns 0 on success, non-zero when the contract is violated or the launch
// itself failed (the caller turns that into an `Err`, never a silent no-op).
// A documented `_opt` site (#162): the int return is the decision, so the launch
// failure is named at the site and cleared, and no sticky is set.
extern "C" int launch_kv_move_rows(
    float* dst, const float* src,
    int dst_row, int src_row, int rows, int elems,
    cudaStream_t stream
) {
    if (rows <= 0 || elems <= 0) return 0;
    if (dst_row < 0 || src_row < 0) return 1;
    minfer_launch_prelude("launch:kv_move_rows", "kv_move_rows");
    kv_move_rows<<<1, minfer_launch_block("launch:kv_move_rows", 256), 0, stream>>>(dst, src, dst_row, src_row, rows, elems);
    return minfer_launch_ok_opt("launch:kv_move_rows", "kv_move_rows") ? 0 : 1;
}


// ─── #223 pre-warm entry for this translation unit ───────────────────────────
// These kernels are plain `__global__` functions, but their module is loaded
// by the pre-warm, so the family keeps its own registration entry.
extern "C" void minfer_prewarm_kv_store_kernels(void) {
    cudaFuncAttributes a;
    MINFER_PREWARM_ONE(a, store_kv_f16);
}
