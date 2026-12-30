// src/cuda/kernels/ops_elementwise.cu — CUDA kernel source for minfer (issue #263 step 2).
//
// Includes the shared declarations/helpers from `common.cuh`; the
// launchers below live in the translation unit that instantiates the
// kernels they launch (no `-rdc`, no cross-TU template reference).
#include "common.cuh"


// ─── Quantize f32 → Q8_0 (1 thread per 32-element block) ─────
// Matches CPU scalar path: half delta + 32 signed int8 values

__global__ void quantize_q8_0(
    const float* __restrict__ x,
    uint8_t* __restrict__ y,
    int dim, int nt
) {
    int nb = dim / 32;
    int total = nt * nb;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int t = tid / nb;
    int b = tid % nb;

    const float* src = x + t * dim + b * 32;
    uint8_t* dst = y + (t * nb + b) * Q8B;

    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; j++) am = fmaxf(am, fabsf(src[j]));
    float d = am / 127.0f;
    float id = (d != 0.0f) ? 1.0f / d : 0.0f;

    *reinterpret_cast<__half*>(dst) = __float2half(d);

    for (int j = 0; j < 32; j++) {
        int q = int(rintf(src[j] * id));
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        dst[2 + j] = uint8_t(int8_t(q));
    }
}

// ─── RMSNorm (32 threads per row, no shared memory) ──────────
// y[t][i] = x[t][i] * rsqrt(mean(x[t]²) + eps) * w[i]

__global__ void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int d, float eps, int n
) {
    int row = blockIdx.x;
    if (row >= n) return;

    int tid = threadIdx.x;
    int d4 = d / 4;

    const float4* x4 = reinterpret_cast<const float4*>(x + row * d);
    // #1109: the reduction and output expression are shared with the Qwen3
    // mixed-quant epilogue through common.cuh (`minfer_rms_norm_scale` /
    // `minfer_rms_norm_apply`) so the fused norm and this launch cannot drift.
    float scale = minfer_rms_norm_scale(x + row * d, d, eps, tid);

    float4* y4 = reinterpret_cast<float4*>(y + row * d);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    for (int i = tid; i < d4; i += WARP) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        y4[i].x = minfer_rms_norm_apply(xv.x, scale, wv.x);
        y4[i].y = minfer_rms_norm_apply(xv.y, scale, wv.y);
        y4[i].z = minfer_rms_norm_apply(xv.z, scale, wv.z);
        y4[i].w = minfer_rms_norm_apply(xv.w, scale, wv.w);
    }
}

// ─── Add bias: y[t][i] += b[i] ───────────────────────────────


// D3-5 1a: decode fused rms_norm + pad40 q8 epilogue. The rms body is
// rms_norm_f32 verbatim (bit-identical f32 y); the pad40 epilogue quantizes
// the same 32-element blocks from the y values in registers.
//
// #1182: one pass — no second __syncthreads and no re-read of y. Eight
// consecutive lanes hold one 32-element block (four y values = one float4
// each): the block amax is an exact max over those 8 lanes (fmaxf + three
// shfl_xor steps), the 4 payload bytes go to out + 4 + 4*g, and the 32-value
// int sum is exact under the 8-lane integer shfl_xor tree. The host launcher
// sizes the block to the hidden dim (`rms_norm_quant_pad40_block`): one pass
// up to d = 4096, balanced passes beyond it. The reduction is bitwise-
// preserved: lanes 0..31 keep the exact 32-thread form's element->lane
// mapping, serial per-lane accumulation order and warp_reduce_sum tree; the
// unroll only deepens load pipelining. scale reaches the whole block through
// shared memory. y keeps the shipped expression `xv * scale * wv` per
// element, the block amax is an exact max over the same 32 y values (order-
// free), every q is the same element-local int(rintf(y * di)) clamped to
// [-128, 127], and the int32 sum is exact under any association — so neither
// y bits nor q8 bytes can move. The ballot mask names exactly the active
// lanes (whole 8-lane groups exist because d % 32 == 0 => d4 % 8 == 0), and
// whole-warp widths keep the group map `i & 7 == tid & 7` across passes.
#define RNQ_MAX_THREADS 1024
__global__ void __launch_bounds__(RNQ_MAX_THREADS) rms_norm_quant_pad40(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint8_t* __restrict__ q8,
    int d, float eps, int n
) {
    int row = blockIdx.x;
    if (row >= n) return;

    int tid = threadIdx.x;
    int d4 = d / 4;

    // D3-7 2c: wide-block geometry. The reduction is bitwise-preserved:
    // lanes 0..31 keep the exact 32-thread form's element->lane mapping,
    // serial per-lane accumulation order and warp_reduce_sum tree; the unroll
    // only deepens load pipelining. scale reaches the whole block through
    // shared memory.
    __shared__ float s_scale;
    float scale;
    if (tid < WARP) {
        const float4* x4 = reinterpret_cast<const float4*>(x + row * d);

        float ss = 0.0f;
        #pragma unroll 8
        for (int i = tid; i < d4; i += WARP) {
            float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_reduce_sum(ss);

        scale = rsqrtf(ss / (float)d + eps);
        if (tid == 0) s_scale = scale;
    }
    __syncthreads();
    scale = s_scale;

    float4* y4 = reinterpret_cast<float4*>(y + row * d);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* x4w = reinterpret_cast<const float4*>(x + row * d);
    int nb = d / 32;
    uint8_t* dst = q8 + (size_t)row * nb * Q8PB;
    int g = tid & 7;  // lane within its 8-lane / 32-element block group

    for (int base = 0; base < d4; base += blockDim.x) {
        int i = base + tid;
        bool act = i < d4;
        unsigned mask = __ballot_sync(0xFFFFFFFFu, act);
        if (!act) continue;

        float4 wv = w4[i];
        float4 xv = x4w[i];
        float4 yv;
        yv.x = xv.x * scale * wv.x;
        yv.y = xv.y * scale * wv.y;
        yv.z = xv.z * scale * wv.z;
        yv.w = xv.w * scale * wv.w;
        y4[i] = yv;

        int b = i >> 3;  // 32-element block index
        float am = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)),
                         fmaxf(fabsf(yv.z), fabsf(yv.w)));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            am = fmaxf(am, __shfl_xor_sync(mask, am, off));
        float dq = am / 127.0f;
        float di = (dq != 0.0f) ? 1.0f / dq : 0.0f;
        uint8_t* out = dst + (size_t)b * Q8PB;
        if (g == 0) *reinterpret_cast<__half*>(out) = __float2half(dq);

        int q0 = int(rintf(yv.x * di));
        q0 = max(-128, min(127, q0));
        int q1 = int(rintf(yv.y * di));
        q1 = max(-128, min(127, q1));
        int q2 = int(rintf(yv.z * di));
        q2 = max(-128, min(127, q2));
        int q3 = int(rintf(yv.w * di));
        q3 = max(-128, min(127, q3));
        uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                   | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                   | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                   | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        *reinterpret_cast<uint32_t*>(out + 4 + 4 * g) = p;
        int ssum = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            ssum += __shfl_xor_sync(mask, ssum, off);
        if (g == 0) *reinterpret_cast<uint32_t*>(out + 36) = uint32_t(ssum);
    }
}

// #1189: decode residual-add + rms_norm_quant_pad40 fusion. The decode loop
// computes `h = a + b` and immediately RMS-normalizes `h`; as two launches that
// is `add_f32` + `rms_norm_quant_pad40` with a full extra read+write of `h`.
// One launch in three phases: (1) every thread writes `h = a + b` (same
// element expression as `add_f32`, so `h` keeps its exact bits); (2) warp 0
// reduces `h` exactly as `rms_norm_quant_pad40` does — same element->lane map,
// serial accumulation order and `warp_reduce_sum` tree; (3) every thread
// writes `y` and the pad40 q8_0 plane from `h`, verbatim from the shipped
// epilogue. `q8 == nullptr` (MINFER_NO_DECODE_A_FUSE) skips only the plane;
// `h` and `y` are still written. `h`/`y` are independent `[n][d]` rasters, so
// the caller's single-row `y = base, h = base + d` window works for n == 1.
__global__ void __launch_bounds__(RNQ_MAX_THREADS) add_rms_norm_quant_pad40(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w,
    float* __restrict__ h,
    float* __restrict__ y,
    uint8_t* __restrict__ q8,
    int d, float eps, int n
) {
    int row = blockIdx.x;
    if (row >= n) return;

    int tid = threadIdx.x;
    int d4 = d / 4;

    // Phase 1: h = a + b.
    const float4* a4 = reinterpret_cast<const float4*>(a + row * d);
    const float4* b4 = reinterpret_cast<const float4*>(b + row * d);
    float4* h4 = reinterpret_cast<float4*>(h + row * d);
    for (int base = 0; base < d4; base += blockDim.x) {
        int i = base + tid;
        if (i < d4) {
            float4 av = a4[i];
            float4 bv = b4[i];
            h4[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
        }
    }
    __syncthreads();

    // Phase 2: reduction over h (warp 0, single load per iteration).
    __shared__ float s_scale;
    if (tid < WARP) {
        float ss = 0.0f;
        #pragma unroll 8
        for (int i = tid; i < d4; i += WARP) {
            float4 v = h4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_reduce_sum(ss);
        float scale = rsqrtf(ss / (float)d + eps);
        if (tid == 0) s_scale = scale;
    }
    __syncthreads();
    float scale = s_scale;

    // Phase 3: y and the pad40 q8_0 plane from h (shipped epilogue).
    float4* y4 = reinterpret_cast<float4*>(y + row * d);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    int nb = d / 32;
    uint8_t* dst = q8 ? q8 + (size_t)row * nb * Q8PB : nullptr;
    int g = tid & 7;  // lane within its 8-lane / 32-element block group

    for (int base = 0; base < d4; base += blockDim.x) {
        int i = base + tid;
        bool act = i < d4;
        unsigned mask = __ballot_sync(0xFFFFFFFFu, act);
        if (!act) continue;

        float4 wv = w4[i];
        float4 xv = h4[i];
        float4 yv;
        yv.x = xv.x * scale * wv.x;
        yv.y = xv.y * scale * wv.y;
        yv.z = xv.z * scale * wv.z;
        yv.w = xv.w * scale * wv.w;
        y4[i] = yv;

        if (!q8) continue;
        int b = i >> 3;  // 32-element block index
        float am = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)),
                         fmaxf(fabsf(yv.z), fabsf(yv.w)));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            am = fmaxf(am, __shfl_xor_sync(mask, am, off));
        float dq = am / 127.0f;
        float di = (dq != 0.0f) ? 1.0f / dq : 0.0f;
        uint8_t* out = dst + (size_t)b * Q8PB;
        if (g == 0) *reinterpret_cast<__half*>(out) = __float2half(dq);

        int q0 = int(rintf(yv.x * di));
        q0 = max(-128, min(127, q0));
        int q1 = int(rintf(yv.y * di));
        q1 = max(-128, min(127, q1));
        int q2 = int(rintf(yv.z * di));
        q2 = max(-128, min(127, q2));
        int q3 = int(rintf(yv.w * di));
        q3 = max(-128, min(127, q3));
        uint32_t p = (uint32_t)(uint8_t)(int8_t)q0
                   | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                   | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                   | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        *reinterpret_cast<uint32_t*>(out + 4 + 4 * g) = p;
        int ssum = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            ssum += __shfl_xor_sync(mask, ssum, off);
        if (g == 0) *reinterpret_cast<uint32_t*>(out + 36) = uint32_t(ssum);
    }
}

__global__ void add_bias_f32(
    float* __restrict__ y,
    const float* __restrict__ b,
    int d
) {
    int t = blockIdx.x, i = threadIdx.x + blockIdx.y * blockDim.x;
    if (i >= d) return;
    y[t * d + i] += b[i];
}

// ─── Element-wise add: z = x + y ─────────────────────────────

__global__ void add_f32(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ z,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    z[tid] = x[tid] + y[tid];
}

// ─── Element-wise multiply: z = x * y ────────────────────────

__global__ void mul_f32(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ z,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    z[tid] = x[tid] * y[tid];
}

// ─── SiLU in-place: y = y / (1 + exp(-y)) ────────────────────

__global__ void silu_f32(float* y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float v = y[tid];
    y[tid] = v / (1.0f + expf(-v));
}

// ─── SwiGLU fused: dst = silu(gate) * up ─────────────────────

// 7e⑤: in-place split swiglu over one buffer — buf[i] = silu(buf[i]) *
// buf[off + i] (the fused FFN concat matmul output: gate rows 0..nf, up
// rows nf..2*nf; results written back into the gate rows).
__global__ void swiglu_f32_off(float* __restrict__ buf, int n, int off) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float g = buf[tid];
    buf[tid] = (g / (1.0f + expf(-g))) * buf[off + tid];
}


// D3-5 1a: decode fused swiglu + pad40 q8 epilogue. Body = swiglu_f32_off
// verbatim (guarded, no early return — every thread reaches the barrier).
// Block bx wrote output elements [bx*256, bx*256+256) = quant blocks
// bx*8 .. bx*8+7, so 8 threads per block re-read them (L1-hot) and quantize;
// across the grid this is the same thread-count as the standalone kernel
// (one thread per 32-block). REQUIRES the 256-thread launch geometry.
__global__ void swiglu_quant_pad40(
    float* __restrict__ buf,
    uint8_t* __restrict__ q8,
    int n, int off
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float g = buf[tid];
        buf[tid] = (g / (1.0f + expf(-g))) * buf[off + tid];
    }
    __syncthreads();
    int b = blockIdx.x * 8 + (int)threadIdx.x;
    if (threadIdx.x < 8 && b < (n >> 5))
        quantize_pad40_block(buf + (size_t)b * 32, q8 + (size_t)b * Q8PB);
}

// #1194: decode two-input swiglu + pad40 q8 epilogue — the unfused-FFN
// (`Op::SwiGLU` with separate gate/up matmul outputs) counterpart of the
// D3-5 1a in-place `swiglu_quant_pad40`. Body = `swiglu_f32` verbatim
// (guarded, no early return — every thread reaches the barrier); block bx
// wrote output elements [bx*256, bx*256+256) = quant blocks bx*8 .. bx*8+7,
// so 8 threads per block re-read them (L1-hot) and quantize; across the grid
// this is the same thread-count as the standalone quantize kernel. REQUIRES
// the 256-thread launch geometry and n % 32 == 0.
__global__ void swiglu_f32_quant_pad40(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    uint8_t* __restrict__ q8,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float g = gate[tid];
        dst[tid] = (g / (1.0f + expf(-g))) * up[tid];
    }
    __syncthreads();
    int b = blockIdx.x * 8 + (int)threadIdx.x;
    if (threadIdx.x < 8 && b < (n >> 5))
        quantize_pad40_block(dst + (size_t)b * 32, q8 + (size_t)b * Q8PB);
}

__global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dst,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float g = gate[tid];
    dst[tid] = (g / (1.0f + expf(-g))) * up[tid];
}

// ─── I32 input decode: positions/token ids arrive as f32::from_bits(v)
// bit patterns (graph convention, alloc.rs fill_input_i32) while the rope /
// store / attention kernels read raw int32. One elementwise pass
// reinterprets the bits into a scratch buffer — fully device-side, so the
// per-layer path needs no host sync (and stays CUDA-Graph-replayable).

__global__ void f32_bits_to_i32(
    const float* __restrict__ src,
    int* __restrict__ dst,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    dst[tid] = __float_as_int(src[tid]);
}

// ─── RoPE (NEOX-style, in-place) ─────────────────────────────
// x layout: [nt][n_head][n_dims] — pairs (x[i], x[i+half])
// NEOX-style: pairs (x[i], x[i+hd/2]) for each head

__global__ void rope_f32(
    float* x,
    int n_head, int n_dims, int nt,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= nt || h >= n_head) return;

    int half = n_dims / 2;
    int base = (t * n_head + h) * n_dims;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = minfer_rope_freq(freqs, i, n_dims, freq_base, freq_scale);
        float theta = positions[t] * freq;
        float cs = cosf(theta), sn = sinf(theta);
        int j = base + i;
        int j2 = j + half;
        float x0 = x[j], x1 = x[j2];
        float2 r = minfer_rope_rotate(x0, x1, cs, sn);
        x[j] = r.x; x[j2] = r.y;
    }
}

// ─── RoPE, interleaved pairs (in-place) ─────────────────────
// #735: Llama 3.x rotates (x[2i], x[2i+1]) — the same pairing Metal's kernel
// takes. Kept as a separate kernel so `rope_f32` stays bit-identical to the
// fused epilogue's `minfer_rope_pair` (the bitwise probe in `d38_probe_tests`).

__global__ void rope_f32_interleaved(
    float* x,
    int n_head, int n_dims, int nt,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= nt || h >= n_head) return;

    int half = n_dims / 2;
    int base = (t * n_head + h) * n_dims;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = minfer_rope_freq(freqs, i, n_dims, freq_base, freq_scale);
        float theta = positions[t] * freq;
        float cs = cosf(theta), sn = sinf(theta);
        int j = base + 2 * i;
        int j2 = j + 1;
        float x0 = x[j], x1 = x[j2];
        float2 r = minfer_rope_rotate(x0, x1, cs, sn);
        x[j] = r.x; x[j2] = r.y;
    }
}

extern "C" {

void launch_swiglu_f32_off(
    float* buf, int n, int off, cudaStream_t stream
) {
    int block = 256;
    int grid = (n + block - 1) / block;
    minfer_launch_prelude("launch:swiglu_f32_off", "swiglu_f32_off");
    swiglu_f32_off<<<grid, minfer_launch_block("launch:swiglu_f32_off", block), 0, stream>>>(buf, n, off);
    minfer_launch_ok("launch:swiglu_f32_off", "swiglu_f32_off");
}


// D3-5 1a: decode fused swiglu + pad40 q8 epilogue. The 256-thread block size
// is part of the epilogue's block->quant-block mapping (8 blocks per 256
// elements) — do not change it without changing the kernel.
void launch_swiglu_quant_pad40(
    float* buf, uint8_t* q8, int n, int off, cudaStream_t stream
) {
    int block = 256;
    int grid = (n + block - 1) / block;
    minfer_launch_prelude("launch:swiglu_quant_pad40", "swiglu_quant_pad40");
    swiglu_quant_pad40<<<grid, minfer_launch_block("launch:swiglu_quant_pad40", block), 0, stream>>>(buf, q8, n, off);
    minfer_launch_ok("launch:swiglu_quant_pad40", "swiglu_quant_pad40");
}

// #1194: decode fused two-input swiglu + pad40 q8 epilogue. The 256-thread
// block size is part of the epilogue's block->quant-block mapping (8 blocks per
// 256 elements) — do not change it without changing the kernel.
void launch_swiglu_f32_quant_pad40(
    const float* gate, const float* up, float* dst, uint8_t* q8, int n, cudaStream_t stream
) {
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((n + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:swiglu_f32_quant_pad40", "swiglu_f32_quant_pad40");
    swiglu_f32_quant_pad40<<<grid, minfer_launch_block("launch:swiglu_f32_quant_pad40", block), 0, stream>>>(gate, up, dst, q8, n);
    minfer_launch_ok("launch:swiglu_f32_quant_pad40", "swiglu_f32_quant_pad40");
}

void launch_quantize_q8_0(
    const float* x, uint8_t* y, int dim, int nt, cudaStream_t stream
) {
    int nb = dim / 32;
    int total = nt * nb;
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((total + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:quantize_q8_0", "quantize_q8_0");
    quantize_q8_0<<<grid, minfer_launch_block("launch:quantize_q8_0", block), 0, stream>>>(x, y, dim, nt);
    minfer_launch_ok("launch:quantize_q8_0", "quantize_q8_0");
}

void launch_rms_norm_f32(
    const float* x, const float* w, float* y,
    int d, float eps, int n, cudaStream_t stream
) {
    dim3 block(WARP, 1, 1);
    dim3 grid(n, 1, 1);
    minfer_launch_prelude("launch:rms_norm_f32", "rms_norm_f32");
    rms_norm_f32<<<grid, minfer_launch_block("launch:rms_norm_f32", block), 0, stream>>>(x, w, y, d, eps, n);
    minfer_launch_ok("launch:rms_norm_f32", "rms_norm_f32");
}


// #1182: block width for rms_norm_quant_pad40 — one pass over the row while
// d4 <= RNQ_MAX_THREADS, balanced passes above it, rounded to whole warps
// (a multiple of 32 also keeps the 8-lane quant groups aligned: d4 is a
// multiple of 8 for every d % 32 == 0). The 256 floor avoids 1-warp launches
// on small shapes (d 64/96). 896..4096 -> 256..1024; 5120 -> 640 (2 passes).
static int rms_norm_quant_pad40_block(int d) {
    int d4 = d / 4;
    int passes = (d4 + RNQ_MAX_THREADS - 1) / RNQ_MAX_THREADS;
    int per = (d4 + passes - 1) / passes;
    int width = ((per + 31) / 32) * 32;
    if (width < 256) width = 256;
    if (width > RNQ_MAX_THREADS) width = RNQ_MAX_THREADS;
    return width;
}

// D3-5 1a: decode fused rms_norm + pad40 q8 epilogue (n==1 decode producers).
void launch_rms_norm_quant_pad40(
    const float* x, const float* w, float* y, uint8_t* q8,
    int d, float eps, int n, cudaStream_t stream
) {
    // #1182: one fused pass at the width the hidden dim calls for (the
    // 128-thread two-phase body was 149.24 us/token on Qwen3-0.6B Q8_0, 4.6 %
    // of the decode kernel time).
    int block = rms_norm_quant_pad40_block(d);
    minfer_launch_prelude("launch:rms_norm_quant_pad40", "rms_norm_quant_pad40");
    rms_norm_quant_pad40<<<n, minfer_launch_block("launch:rms_norm_quant_pad40", block), 0, stream>>>(x, w, y, q8, d, eps, n);
    minfer_launch_ok("launch:rms_norm_quant_pad40", "rms_norm_quant_pad40");
}

// #1189: decode fused residual add + rms_norm_quant_pad40 (same geometry as
// the rms producer; one launch replaces add_f32 + rms_norm_quant_pad40).
void launch_add_rms_norm_quant_pad40(
    const float* a, const float* b, const float* w, float* h, float* y,
    uint8_t* q8, int d, float eps, int n, cudaStream_t stream
) {
    int block = rms_norm_quant_pad40_block(d);
    minfer_launch_prelude("launch:add_rms_norm_quant_pad40", "add_rms_norm_quant_pad40");
    add_rms_norm_quant_pad40<<<n, minfer_launch_block("launch:add_rms_norm_quant_pad40", block), 0, stream>>>(a, b, w, h, y, q8, d, eps, n);
    minfer_launch_ok("launch:add_rms_norm_quant_pad40", "add_rms_norm_quant_pad40");
}

void launch_add_bias_f32(
    float* y, const float* b, int d, int n, cudaStream_t stream
) {
    dim3 block(64, 1, 1); // 64 threads in x, grid y handles dim remainder
    dim3 grid(n, (d + 63) / 64, 1);
    minfer_launch_prelude("launch:add_bias_f32", "add_bias_f32");
    add_bias_f32<<<grid, minfer_launch_block("launch:add_bias_f32", block), 0, stream>>>(y, b, d);
    minfer_launch_ok("launch:add_bias_f32", "add_bias_f32");
}

void launch_add_f32(
    const float* x, const float* y, float* z, int n, cudaStream_t stream
) {
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((n + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:add_f32", "add_f32");
    add_f32<<<grid, minfer_launch_block("launch:add_f32", block), 0, stream>>>(x, y, z, n);
    minfer_launch_ok("launch:add_f32", "add_f32");
}

void launch_mul_f32(
    const float* x, const float* y, float* z, int n, cudaStream_t stream
) {
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((n + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:mul_f32", "mul_f32");
    mul_f32<<<grid, minfer_launch_block("launch:mul_f32", block), 0, stream>>>(x, y, z, n);
    minfer_launch_ok("launch:mul_f32", "mul_f32");
}

void launch_silu_f32(float* y, int n, cudaStream_t stream) {
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((n + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:silu_f32", "silu_f32");
    silu_f32<<<grid, minfer_launch_block("launch:silu_f32", block), 0, stream>>>(y, n);
    minfer_launch_ok("launch:silu_f32", "silu_f32");
}

void launch_swiglu_f32(
    const float* gate, const float* up, float* dst, int n, cudaStream_t stream
) {
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((n + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:swiglu_f32", "swiglu_f32");
    swiglu_f32<<<grid, minfer_launch_block("launch:swiglu_f32", block), 0, stream>>>(gate, up, dst, n);
    minfer_launch_ok("launch:swiglu_f32", "swiglu_f32");
}

void launch_f32_bits_to_i32(
    const float* src, int* dst, int n, cudaStream_t stream
) {
    int block_sz = 256;
    dim3 block(block_sz, 1, 1);
    dim3 grid((n + block_sz - 1) / block_sz, 1, 1);
    minfer_launch_prelude("launch:f32_bits_to_i32", "f32_bits_to_i32");
    f32_bits_to_i32<<<grid, minfer_launch_block("launch:f32_bits_to_i32", block), 0, stream>>>(src, dst, n);
    minfer_launch_ok("launch:f32_bits_to_i32", "f32_bits_to_i32");
}

void launch_rope_f32(
    float* x, int n_head, int n_dims, int nt,
    float freq_base, float freq_scale,
    RopeFreqs freqs,
    const int* positions, int style, cudaStream_t stream
) {
    int block_sz = 64; // threads per head dimension
    dim3 block(block_sz, 1, 1);
    dim3 grid(nt, n_head, 1);
    minfer_launch_prelude("launch:rope_f32", "rope_f32");
    if (style == 1) {
        rope_f32_interleaved<<<grid, minfer_launch_block("launch:rope_f32", block), 0, stream>>>(x, n_head, n_dims, nt, freq_base, freq_scale, freqs, positions);
    } else {
        rope_f32<<<grid, minfer_launch_block("launch:rope_f32", block), 0, stream>>>(x, n_head, n_dims, nt, freq_base, freq_scale, freqs, positions);
    }
    minfer_launch_ok("launch:rope_f32", "rope_f32");
}
}


// ─── #223 pre-warm entry for this translation unit ───────────────────────────
// These kernels are plain `__global__` functions, but their module is loaded
// by the pre-warm, so the family keeps its own registration entry.
extern "C" void minfer_prewarm_ops_elementwise_kernels(void) {
    cudaFuncAttributes a;
    MINFER_PREWARM_ONE(a, swiglu_f32_off);
    MINFER_PREWARM_ONE(a, rms_norm_f32);
    MINFER_PREWARM_ONE(a, rope_f32);
}
