// src/cuda/kernels/attention_decode.cu — CUDA kernel source for minfer (issue #263 step 2).
//
// Includes the shared declarations/helpers from `common.cuh`; the
// launchers below live in the translation unit that instantiates the
// kernels they launch (no `-rdc`, no cross-TU template reference).
#include "common.cuh"


// ─── GQA Attention (online softmax, 32 threads/head/token) ───
// q/k/v/o layout: [nt][nh][hd]; k/v stored as [nkv][nk][hd]

// 8b: GQA attention over an f16 KV cache — exact structural mirror of
// gqa_attn_f32 (same online softmax, same reductions); the ONLY difference
// is the K/V load mechanics: half4 → float4 conversions, f32 accumulation
// everywhere (Metal pl_gqa_attn_f16 precision class).

template <bool CAUSAL, bool MAP>
__global__ void gqa_attn_f32_f16kv(
    const float* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    float* __restrict__ o,
    const int* bound,
    int nh, int nk, int hd,
    float scale, int nt
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= nt || h >= nh) return;

    int row0, nkv;
    attn_extent<CAUSAL, MAP>(bound, t, nt, row0, nkv);
    int gqa = nh / nk;
    int hk = h / gqa;
    int ne_q = nh * hd;
    int stride_kv = nk * hd;

    const float* qhead = q + t * ne_q + h * hd;
    float* ohead = o + t * ne_q + h * hd;

    int tid = threadIdx.x;
    int hd4 = hd / 4;
    const float4* q4 = reinterpret_cast<const float4*>(qhead);

    // Online softmax with persistent accumulators
    const int NE = 2;
    const int C = WARP * NE;

    float mx = -INFINITY;
    float S = 0.0f;
    float4 oc[32];
    #pragma unroll
    for (int i = 0; i < hd4; i++) oc[i] = make_float4(0, 0, 0, 0);

    for (int batch = 0; batch < nkv; batch += C) {
        float s0 = -INFINITY, s1 = -INFINITY;
        int kv0 = batch + tid * NE;
        int kv1 = kv0 + 1;

        if (kv0 < nkv) {
            const __half* krow = k + (size_t)kv_cell<MAP>(bound, t, row0, kv0) * stride_kv + hk * hd;
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 qv = q4[i], kvv = h4_to_f4(krow + i * 4);
                d += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
            }
            s0 = d * scale;
        }
        if (kv1 < nkv) {
            const __half* krow = k + (size_t)kv_cell<MAP>(bound, t, row0, kv1) * stride_kv + hk * hd;
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 qv = q4[i], kvv = h4_to_f4(krow + i * 4);
                d += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
            }
            s1 = d * scale;
        }

        float batch_mx = fmaxf(s0, s1);
        // Warp-level max reduction
        for (int off = 16; off > 0; off >>= 1)
            batch_mx = fmaxf(batch_mx, __shfl_xor_sync(0xFFFFFFFF, batch_mx, off));
        float new_mx = fmaxf(mx, batch_mx);
        float corr = expf(mx - new_mx);

        float e0 = expf(s0 - new_mx);
        float e1 = expf(s1 - new_mx);

        #pragma unroll
        for (int i = 0; i < hd4; i++) oc[i].x *= corr, oc[i].y *= corr, oc[i].z *= corr, oc[i].w *= corr;
        S *= corr;

        if (kv0 < nkv) {
            const __half* vrow = v + (size_t)kv_cell<MAP>(bound, t, row0, kv0) * stride_kv + hk * hd;
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 vv = h4_to_f4(vrow + i * 4);
                oc[i].x += e0 * vv.x; oc[i].y += e0 * vv.y;
                oc[i].z += e0 * vv.z; oc[i].w += e0 * vv.w;
            }
        }
        if (kv1 < nkv) {
            const __half* vrow = v + (size_t)kv_cell<MAP>(bound, t, row0, kv1) * stride_kv + hk * hd;
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 vv = h4_to_f4(vrow + i * 4);
                oc[i].x += e1 * vv.x; oc[i].y += e1 * vv.y;
                oc[i].z += e1 * vv.z; oc[i].w += e1 * vv.w;
            }
        }
        S += e0 + e1;
        mx = new_mx;
    }

    // Warp-level reduction of S and oc
    S = warp_reduce_sum(S);
    #pragma unroll
    for (int i = 0; i < hd4; i++) {
        oc[i].x = warp_reduce_sum(oc[i].x);
        oc[i].y = warp_reduce_sum(oc[i].y);
        oc[i].z = warp_reduce_sum(oc[i].z);
        oc[i].w = warp_reduce_sum(oc[i].w);
    }

    float inv = (S > 0.0f) ? (1.0f / S) : 0.0f;
    float4* o4 = reinterpret_cast<float4*>(ohead);
    #pragma unroll
    for (int i = 0; i < hd4; i++) {
        o4[i].x = oc[i].x * inv;
        o4[i].y = oc[i].y * inv;
        o4[i].z = oc[i].z * inv;
        o4[i].w = oc[i].w * inv;
    }
}

// ─── 8d: split-K decode attention (flash-decoding) ───────────
// The single-warp-per-(token,head) online-softmax kernel leaves the GPU idle
// at nt == 1 (28 warps total at 7B) — nsys showed 48% of the 7B decode step
// at 2K ctx. Pass 1 scans SPLITS KV chunks in parallel (fixed grid, device-
// side range split so CUDA Graph capture stays valid); pass 2 merges the
// partial (mx, S, oc) results. Partial layout: [SPLITS][nh][pstr] floats,
// pstr = (4+hd+3)&~3 — oc starts at float offset 4 so the float4 writes are
// 16-byte aligned. Scratch is a fixed-size state buffer (nh/hd are graph
// constants), grown during warmup — never inside a capture window.
//
// R-followup rewrite (dim-parallel lanes). nsys on the previous version
// showed: (a) the hd-wide float4 oc[32] accumulator is runtime-indexed
// (hd is a kernel argument) so it lives in LOCAL MEMORY — ~80 MB of local
// traffic per layer, re-read+re-written on every online-softmax rescale;
// (b) each lane walked whole K/V rows with 4-byte loads — 64 scattered
// sector requests per row (12.5% sector utilization), L1-bandwidth bound;
// (c) only 224 single-warp blocks (~4.7 warps/SM). Net: ~150 us/layer at
// 7B @2K (~28 GB/s effective on a 4.3 MB K+V read) — the entire @2K
// decode gap to llama.cpp (28 x 151 us = 4.2 ms of a ~25.8 ms step) — and
// it got MONOTONICALLY worse with more splits (148 -> 172 -> 419 -> 609 us
// for 8/16/32/64) because more resident warps thrash L1 with the local
// oc arrays. Now each lane owns 4 fixed dims: the accumulator is ONE
// float4 in registers (zero spill, hd <= 128 enforced by the dispatch),
// every K/V access is a perfectly-coalesced row instruction, and the row
// dot is a warp reduction. Rows run in batches of 4 with BOTH the K and the
// V rows of each batch staged into registers before the serial online-softmax
// chain starts (D2 — the inline-V form exposed a full memory latency per row;
// see docs/CUDA_OPTIMIZATION.md P7 D2). Idle splits still write an mx=-INF/S=0 partial
// that the combine weights to zero; the [SPLITS][nh][pstr] layout is
// unchanged (combine untouched).

#define ATTN_SPLITS 32

// C4 S2b: `kv_ld4<KV>` and its two specialisations are gone — the single load
// idiom is `kv4<LAYOUT>` (defined with the layout tag above), so both the split
// body and the general kernel read a KV row the same way.

// D3-4 L1: the incumbent D2-staged 1-warp body, refactored into a device
// function so the incumbent kernel and the hybrid dispatch (below) share ONE
// source. The math is byte-identical to the pre-refactor kernel (same rows,
// same order, same per-row ops; only the index setup moved to the callers).
//
// C4 S2b: `LAYOUT` + `row_bytes` replace `typename KV` + `stride_kv`. The f32 and
// f16 instantiations issue the same loads as before (`row_bytes = nk * hd * 4` is
// the byte form of the old `stride_kv`), and the same cells are named in the same
// order — only the address arithmetic moved into `kv_row` / `kv4`.
template <int LAYOUT, bool CAUSAL, bool MAP, bool Q8DP4A = false, bool Q8WIDE = false>
__device__ __forceinline__ void attn_split_1w_body(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* __restrict__ bound, int qt,
    int row0, int nkv, int sp, int h,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes, int lane_id,
    float* __restrict__ dst_override
) {
    const int SPLITS = ATTN_SPLITS;
    int chunk = (nkv + SPLITS - 1) / SPLITS;
    int lo = sp * chunk;
    int hi = min(nkv, lo + chunk);

    int gqa = nh / nk;
    int hk = h / gqa;
    // Each lane owns 4 consecutive dims (hd % 4 == 0 and hd <= 128 are
    // enforced by the dispatch); lanes with d0 >= hd are idle but keep
    // participating in the warp reductions (zero contribution).
    int d0 = lane_id * 4;
    bool live = d0 < hd;
    const float4 q4 = live ? *reinterpret_cast<const float4*>(q + h * hd + d0)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // #186: when the Q8_0 K dot accumulates in `int` (`__dp4a`), the lane's four
    // query values are quantized once against their 32-element block's `amax`.
    // The eight lanes that share a block reduce with three `shfl_xor` offsets
    // (4/2/1 stay inside the 8-lane group), so every lane gets the block's
    // scale; K is then read as int8 and never converted to float. `qscale` is
    // the query's block scale, `qk` its packed int8 (zero for idle lanes).
    int qk = 0;
    float qscale = 0.0f;
    if (Q8DP4A) {
        float amax = live ? fmaxf(fmaxf(fabsf(q4.x), fabsf(q4.y)), fmaxf(fabsf(q4.z), fabsf(q4.w)))
                          : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off));
        qscale = amax / 127.0f;
        const float qid = (qscale != 0.0f) ? (1.0f / qscale) : 0.0f;
        if (live) {
            signed char c0 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(q4.x * qid)));
            signed char c1 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(q4.y * qid)));
            signed char c2 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(q4.z * qid)));
            signed char c3 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(q4.w * qid)));
            qk = ((int)(unsigned char)c0) | ((int)(unsigned char)c1 << 8) |
                 ((int)(unsigned char)c2 << 16) | ((int)(unsigned char)c3 << 24);
        }
    }

    float mx = -INFINITY, S = 0.0f;
    float4 oc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int base = lo; base < hi; base += 4) {
        int nr = min(4, hi - base); // warp-uniform
        // C8b S4: a map's runs are long, so four consecutive rows almost always
        // sit inside one run. Resolve the batch's first row (and how many rows its
        // run holds) once, then every other row is an add; a run boundary *inside*
        // the batch falls back to the walk, so the rows are still named in linear
        // order. For the contiguous modes `left >= 4` and this is the same `base +
        // j` arithmetic as before (the template folds the fallback away).
        int cell[4];
        {
            int left;
            const int at = kv_cell_left<MAP>(bound, qt, row0, base, left);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                cell[j] = (j < left) ? (at + j) : kv_cell<MAP>(bound, qt, row0, base + j);
        }
        // D2: stage BOTH K and V for the whole 4-row window before the first
        // softmax step. All 8 row loads then issue back-to-back and their
        // latency overlaps the serial chain; the old form relied on the
        // compiler hoisting the inline V loads, which it does not do across
        // the shfl/softmax dependency chain (D1 probe: −11% hot-L2, D2 probe:
        // −42% cold-DRAM vs inline V; bitwise-identical — same rows, same
        // order, same per-row ops, only the load scheduling changes).
        float4 k4[4], v4[4];
        int ki4[4];
        float kd4[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const bool use = live && j < nr;
            if (Q8DP4A) {
                // The packed K word and its block scale; no float conversion.
                if (use) {
                    kv4_q8_0_packed<Q8WIDE>(
                        kv_row(k, cell[j], row_bytes), hk * hd + d0, ki4[j], kd4[j]);
                } else {
                    ki4[j] = 0;
                    kd4[j] = 0.0f;
                }
            } else {
                k4[j] = use
                    ? kv4<LAYOUT, Q8WIDE>(kv_row(k, cell[j], row_bytes), hk * hd + d0)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            v4[j] = use
                ? kv4<LAYOUT, Q8WIDE>(kv_row(v, cell[j], row_bytes), hk * hd + d0)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= nr) break; // warp-uniform: all lanes exit together
            // Full-row dot: this lane's 4-dim partial, then a warp reduction
            // so every lane holds the row's complete dot (uniform softmax).
            float d;
            if (Q8DP4A) {
                // `qk`/`ki4` carry the two int8 quads; `qscale * kd4` is the
                // pair of block scales, applied per lane because block scale is
                // a per-lane (per-32-element-block) value inside the row.
                d = (float)__dp4a(qk, ki4[j], 0) * (qscale * kd4[j]);
            } else {
                d = q4.x * k4[j].x + q4.y * k4[j].y + q4.z * k4[j].z + q4.w * k4[j].w;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                d += __shfl_xor_sync(0xFFFFFFFF, d, off);
            float s = d * scale;
            float nmx = fmaxf(mx, s);
            float corr = expf(mx - nmx);
            float e = expf(s - nmx);
            S = S * corr + e;
            mx = nmx;
            if (live) {
                float4 vv = v4[j];
                oc.x = oc.x * corr + e * vv.x;
                oc.y = oc.y * corr + e * vv.y;
                oc.z = oc.z * corr + e * vv.z;
                oc.w = oc.w * corr + e * vv.w;
            }
        }
    }

    // No cross-lane reduction needed: each lane owns distinct dims.
    float* dst = dst_override != nullptr
        ? dst_override
        : partial + ((size_t)sp * nh + h) * pstr;
    if (lane_id == 0) {
        dst[0] = mx;
        dst[1] = S;
    }
    if (live) {
        *reinterpret_cast<float4*>(dst + 4 + d0) = oc; // 16B-aligned via pstr
    }
}

// E2 (#842) put two KV cells in one warp at hd 64 (16-lane groups, 4 dims per
// lane) and measured 38.53 -> 20.58 µs/layer. E3 (#847) takes the same lever one
// step further: four 8-lane groups, 8 dims per lane, so one warp keeps four
// cells in flight and the split's cell range divides by four. The K dot becomes
// two `dp4a` (one per 4-dim half) summed in `int` — exact — and the reduction is
// 8-wide, so it is 3 shuffles instead of 4. The query quantization is unchanged
// bit for bit: a Q8_0 block is still the same 32 dims (four lanes here, eight
// there), so `amax` covers the same 32 values and every dim's quant is the same.
// The four groups' (mx,S,oc) are merged pairwise with the combine kernel's
// formula, a different association again: tolerance-class, not bitwise.
//
// `hd == 64` only (the caller gates it): 8 lanes × 8 dims = 64, one Q8_0 block
// per 4-lane subgroup.

/// Pack four f32 values into one `int` of int8 quants (little-endian byte
/// order), the layout `__dp4a` wants — the per-lane half of the query
/// quantization the 16-lane body did inline.
static __device__ __forceinline__ int q8_0_pack4(float4 x, float qid) {
    const int c0 = (int)fminf(127.0f, fmaxf(-128.0f, rintf(x.x * qid)));
    const int c1 = (int)fminf(127.0f, fmaxf(-128.0f, rintf(x.y * qid)));
    const int c2 = (int)fminf(127.0f, fmaxf(-128.0f, rintf(x.z * qid)));
    const int c3 = (int)fminf(127.0f, fmaxf(-128.0f, rintf(x.w * qid)));
    return (c0 & 0xFF) | ((c1 & 0xFF) << 8) | ((c2 & 0xFF) << 16) | ((c3 & 0xFF) << 24);
}

/// The four `float4` lanes of `x`, permuted by one XOR shuffle — the merge's unit.
static __device__ __forceinline__ float4 shfl4_xor(float4 x, int off) {
    float4 r;
    r.x = __shfl_xor_sync(0xFFFFFFFF, x.x, off);
    r.y = __shfl_xor_sync(0xFFFFFFFF, x.y, off);
    r.z = __shfl_xor_sync(0xFFFFFFFF, x.z, off);
    r.w = __shfl_xor_sync(0xFFFFFFFF, x.w, off);
    return r;
}

template <bool MAP>
__device__ __forceinline__ void attn_split_1w_body_q8_4cell(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* __restrict__ bound, int qt,
    int row0, int nkv, int sp, int h,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes, int lane_id
) {
    constexpr int SPLITS = ATTN_SPLITS;
    const int chunk = (nkv + SPLITS - 1) / SPLITS;
    const int lo = sp * chunk;
    const int hi = min(nkv, lo + chunk);
    const int quart = (chunk + 3) / 4;  // cells per group (loop bound, uniform)
    const int g = lane_id >> 3;         // 0..3
    const int li = lane_id & 7;
    const int d0 = li * 8;
    const bool live = d0 < hd;
    const int lo_g = lo + g * quart;
    const int hi_g = min(hi, lo_g + quart);
    const int len_g = hi_g - lo_g;      // 0 on an empty group / idle split

    const int gqa = nh / nk;
    const int hk = h / gqa;
    const float4 qa = live ? *reinterpret_cast<const float4*>(q + h * hd + d0)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 qb = live ? *reinterpret_cast<const float4*>(q + h * hd + d0 + 4)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Query quantization: a Q8_0 block is 32 dims = this lane's 4-lane
    // subgroup, so the reduce is 2 steps and its 8 dims share one block scale.
    int qka = 0, qkb = 0;
    float qscale = 0.0f;
    {
        float amax = live ? fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                                  fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))))
                          : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off));
        qscale = amax / 127.0f;
        const float qid = (qscale != 0.0f) ? (1.0f / qscale) : 0.0f;
        if (live) {
            qka = q8_0_pack4(qa, qid);
            qkb = q8_0_pack4(qb, qid);
        }
    }

    float mx = -INFINITY, S = 0.0f;
    float4 oa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ob = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int base_l = 0; base_l < quart; base_l += 4) {
        const int nr = min(4, quart - base_l);  // warp-uniform
        const int base = lo_g + base_l;
        int cell[4];
        {
            // C8b S4: a map's runs are long, so four consecutive rows almost
            // always sit inside one run — resolve the batch's first row (and how
            // many rows its run holds) once, then every other row is an add; a
            // run boundary *inside* the batch falls back to the walk. For the
            // contiguous modes `left >= 4` and this folds back to `base + j`.
            int left;
            const int at = kv_cell_left<MAP>(bound, qt, row0, base, left);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                cell[j] = (j < left) ? (at + j) : kv_cell<MAP>(bound, qt, row0, base + j);
        }
        int kia[4], kib[4];
        float kd4[4];
        float4 va[4], vb[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const bool use = live && j < nr && (base_l + j < len_g);
            if (use) {
                const char* kr = kv_row(k, cell[j], row_bytes);
                kv4_q8_0_packed<true>(kr, hk * hd + d0, kia[j], kd4[j]);
                kv4_q8_0_packed<true>(kr, hk * hd + d0 + 4, kib[j], kd4[j]);
                const char* vr = kv_row(v, cell[j], row_bytes);
                va[j] = kv4<KV_LAYOUT_Q8_0, true>(vr, hk * hd + d0);
                vb[j] = kv4<KV_LAYOUT_Q8_0, true>(vr, hk * hd + d0 + 4);
            } else {
                kia[j] = 0;
                kib[j] = 0;
                kd4[j] = 0.0f;
                va[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                vb[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= nr) break;
            float d = (float)(__dp4a(qka, kia[j], 0) + __dp4a(qkb, kib[j], 0)) * (qscale * kd4[j]);
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                d += __shfl_xor_sync(0xFFFFFFFF, d, off, 8);
            const bool valid = live && (base_l + j < len_g);
            const float s = valid ? d * scale : -INFINITY;
            // An invalid row must not enter the online softmax: mx is -INF
            // there, and expf(-INF - -INF) is NaN (an empty group would poison
            // the merge). Masked, not branched, so the warp stays converged.
            const float nmx = valid ? fmaxf(mx, s) : mx;
            const float corr = valid ? expf(mx - nmx) : 1.0f;
            const float e = valid ? expf(s - nmx) : 0.0f;
            S = S * corr + e;
            mx = nmx;
            if (live) {
                oa.x = oa.x * corr + e * va[j].x;
                oa.y = oa.y * corr + e * va[j].y;
                oa.z = oa.z * corr + e * va[j].z;
                oa.w = oa.w * corr + e * va[j].w;
                ob.x = ob.x * corr + e * vb[j].x;
                ob.y = ob.y * corr + e * vb[j].y;
                ob.z = ob.z * corr + e * vb[j].z;
                ob.w = ob.w * corr + e * vb[j].w;
            }
        }
    }

    // Merge the four groups pairwise (offset 8, then 16) with the split-combine
    // formula. A group with no cells keeps mx = -INF, S = 0; two empty groups
    // must stay -INF (the combine weights them to zero) rather than NaN.
    #pragma unroll
    for (int lvl = 0; lvl < 2; lvl++) {
        const int off = 8 << lvl;
        const float pmx = __shfl_xor_sync(0xFFFFFFFF, mx, off);
        const float pS = __shfl_xor_sync(0xFFFFFFFF, S, off);
        const float4 pa = shfl4_xor(oa, off);
        const float4 pb = shfl4_xor(ob, off);
        if (!(mx == -INFINITY && pmx == -INFINITY)) {
            const float m = fmaxf(mx, pmx);
            const float wA = expf(mx - m);
            const float wB = expf(pmx - m);
            S = S * wA + pS * wB;
            oa.x = oa.x * wA + pa.x * wB;
            oa.y = oa.y * wA + pa.y * wB;
            oa.z = oa.z * wA + pa.z * wB;
            oa.w = oa.w * wA + pa.w * wB;
            ob.x = ob.x * wA + pb.x * wB;
            ob.y = ob.y * wA + pb.y * wB;
            ob.z = ob.z * wA + pb.z * wB;
            ob.w = ob.w * wA + pb.w * wB;
            mx = m;
        }
    }

    // Group 0 owns the split's one partial.
    if (g == 0) {
        float* dst = partial + ((size_t)sp * nh + h) * pstr;
        if (li == 0) {
            dst[0] = mx;
            dst[1] = S;
        }
        if (live) {
            *reinterpret_cast<float4*>(dst + 4 + d0) = oa;
            *reinterpret_cast<float4*>(dst + 4 + d0 + 4) = ob;
        }
    }
}

// #851: the element-format sibling of `attn_split_1w_body_q8_4cell` for
// `hd == 64`. Four 8-lane groups hold four KV cells in flight, each lane owns
// 8 dims (two float4s) so the K dot is two float4 products plus one 8-wide
// shuffle reduction (3 shuffles instead of the 16-lane body's 5) and the query
// is read as two float4s. The four groups' (mx, S, oc) merge pairwise with the
// split-combine formula — a different association from the 16-lane body, so
// this is a tolerance class, not bitwise. `hd == 64` only (caller gates it),
// and only for the element layouts (f16/f32); the packed Q8_0 arm keeps its own
// 4-cell body and hd 128 keeps the 1-warp / 4-warp hybrid bodies.
// #851: 8-element K/V load for the hd-64 element 4-cell body. An F16 row is
// 16-byte aligned at every 8-dim boundary (`hk * hd * 2` is a multiple of 128
// and `d0 * 2 = li * 16`), so eight halves load as one 16-byte transaction and
// convert through four `__half2` pairs; F32 is two float4 loads. The returned
// `a`/`b` hold dims d0..d0+3 and d0+4..d0+7 — the same per-dim values the
// 16-lane body's `kv4<LAYOUT>` reads in two calls.
template <int LAYOUT>
static __device__ __forceinline__ void kv8_elem(
    const char* row, int elem, float4& a, float4& b
) {
    if constexpr (LAYOUT == KV_LAYOUT_F16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(row) + elem);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        a = make_float4(f0.x, f0.y, f1.x, f1.y);
        b = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        a = *reinterpret_cast<const float4*>(row + (size_t)elem * 4);
        b = *reinterpret_cast<const float4*>(row + (size_t)(elem + 4) * 4);
    }
}

template <int LAYOUT, bool MAP>
__device__ __forceinline__ void attn_split_1w_body_elem_4cell(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* __restrict__ bound, int qt,
    int row0, int nkv, int sp, int h,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes, int lane_id
) {
    constexpr int SPLITS = ATTN_SPLITS;
    const int chunk = (nkv + SPLITS - 1) / SPLITS;
    const int lo = sp * chunk;
    const int hi = min(nkv, lo + chunk);
    const int quart = (chunk + 3) / 4;  // cells per group (loop bound, uniform)
    const int g = lane_id >> 3;         // 0..3
    const int li = lane_id & 7;
    const int d0 = li * 8;
    const bool live = d0 < hd;
    const int lo_g = lo + g * quart;
    const int hi_g = min(hi, lo_g + quart);
    const int len_g = hi_g - lo_g;      // 0 on an empty group / idle split

    const int gqa = nh / nk;
    const int hk = h / gqa;
    const float4 qa = live ? *reinterpret_cast<const float4*>(q + h * hd + d0)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 qb = live ? *reinterpret_cast<const float4*>(q + h * hd + d0 + 4)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float mx = -INFINITY, S = 0.0f;
    float4 oa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ob = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int base_l = 0; base_l < quart; base_l += 4) {
        const int nr = min(4, quart - base_l);  // warp-uniform
        const int base = lo_g + base_l;
        int cell[4];
        {
            // Same C8b S4 batch walk as the q8 4-cell body: a map's runs are
            // long, so resolve the first row and its run length once; a run
            // boundary inside the batch falls back to the walk. Contiguous
            // modes fold back to `base + j`.
            int left;
            const int at = kv_cell_left<MAP>(bound, qt, row0, base, left);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                cell[j] = (j < left) ? (at + j) : kv_cell<MAP>(bound, qt, row0, base + j);
        }
        float4 ka[4], kb[4], va[4], vb[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const bool use = live && j < nr && (base_l + j < len_g);
            if (use) {
                kv8_elem<LAYOUT>(kv_row(k, cell[j], row_bytes), hk * hd + d0, ka[j], kb[j]);
                kv8_elem<LAYOUT>(kv_row(v, cell[j], row_bytes), hk * hd + d0, va[j], vb[j]);
            } else {
                ka[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                kb[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                va[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                vb[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= nr) break;  // warp-uniform: all lanes exit together
            float d = qa.x * ka[j].x + qa.y * ka[j].y + qa.z * ka[j].z + qa.w * ka[j].w
                    + qb.x * kb[j].x + qb.y * kb[j].y + qb.z * kb[j].z + qb.w * kb[j].w;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                d += __shfl_xor_sync(0xFFFFFFFF, d, off, 8);
            const bool valid = live && (base_l + j < len_g);
            const float s = valid ? d * scale : -INFINITY;
            // Masked, not branched: an invalid row must not enter the online
            // softmax (`expf(-INF - -INF)` is NaN and would poison the merge).
            const float nmx = valid ? fmaxf(mx, s) : mx;
            const float corr = valid ? expf(mx - nmx) : 1.0f;
            const float e = valid ? expf(s - nmx) : 0.0f;
            S = S * corr + e;
            mx = nmx;
            if (live) {
                oa.x = oa.x * corr + e * va[j].x;
                oa.y = oa.y * corr + e * va[j].y;
                oa.z = oa.z * corr + e * va[j].z;
                oa.w = oa.w * corr + e * va[j].w;
                ob.x = ob.x * corr + e * vb[j].x;
                ob.y = ob.y * corr + e * vb[j].y;
                ob.z = ob.z * corr + e * vb[j].z;
                ob.w = ob.w * corr + e * vb[j].w;
            }
        }
    }

    // Merge the four groups pairwise (offset 8, then 16) with the split-combine
    // formula; two empty groups must stay -INF rather than NaN.
    #pragma unroll
    for (int lvl = 0; lvl < 2; lvl++) {
        const int off = 8 << lvl;
        const float pmx = __shfl_xor_sync(0xFFFFFFFF, mx, off);
        const float pS = __shfl_xor_sync(0xFFFFFFFF, S, off);
        const float4 pa = shfl4_xor(oa, off);
        const float4 pb = shfl4_xor(ob, off);
        if (!(mx == -INFINITY && pmx == -INFINITY)) {
            const float m = fmaxf(mx, pmx);
            const float wA = expf(mx - m);
            const float wB = expf(pmx - m);
            S = S * wA + pS * wB;
            oa.x = oa.x * wA + pa.x * wB;
            oa.y = oa.y * wA + pa.y * wB;
            oa.z = oa.z * wA + pa.z * wB;
            oa.w = oa.w * wA + pa.w * wB;
            ob.x = ob.x * wA + pb.x * wB;
            ob.y = ob.y * wA + pb.y * wB;
            ob.z = ob.z * wA + pb.z * wB;
            ob.w = ob.w * wA + pb.w * wB;
            mx = m;
        }
    }

    // Group 0 owns the split's one partial.
    if (g == 0) {
        float* dst = partial + ((size_t)sp * nh + h) * pstr;
        if (li == 0) {
            dst[0] = mx;
            dst[1] = S;
        }
        if (live) {
            *reinterpret_cast<float4*>(dst + 4 + d0) = oa;
            *reinterpret_cast<float4*>(dst + 4 + d0 + 4) = ob;
        }
    }
}

template <int LAYOUT, bool CAUSAL, bool MAP, bool Q8DP4A = false, bool Q8WIDE = false>
__global__ void gqa_attn_split_partial(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* bound,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes,
    int rpw_gate
) {
    // E1b: `bound` is `positions` when CAUSAL (nt == 1 for this decode path) and
    // the `[lo, hi)` span otherwise; row0 is 0 and nkv is `positions[0] + 1` in
    // the causal instantiation, so its arithmetic is the pre-E1 code.
    int row0, nkv;
    attn_extent<CAUSAL, MAP>(bound, 0, 1, row0, nkv);
    // D3-4 L1 dual-kernel dispatch: when rpw_gate > 0 and the 4-warp kernel
    // owns this nkv (rpw >= rpw_gate), exit before touching anything — the
    // hybrid kernel writes the partial. The branch is nkv-uniform across the
    // whole grid (bound[0] is launch-wide), so this stays replay-safe,
    // and for every nkv the incumbent path takes, the arithmetic in the body
    // is unchanged (bitwise; dump-memcmp gated). A packed cache passes
    // `rpw_gate = 0` (the hybrid body is f16-typed), so this branch folds away.
    if (rpw_gate > 0) {
        const int chunk0 = (nkv + ATTN_SPLITS - 1) / ATTN_SPLITS;
        if (((chunk0 + 3) >> 2) >= rpw_gate) return;
    }
    // E2 (#842) / E3 (#847): at hd 64 the packed decode body keeps four cells in
    // flight per warp (four 8-lane groups, 8 dims per lane).
    if constexpr (Q8DP4A && Q8WIDE) {
        if (hd == 64) {
            attn_split_1w_body_q8_4cell<MAP>(q, k, v, partial, bound, 0, row0, nkv,
                                             blockIdx.x, blockIdx.y, nh, nk, hd, scale, pstr,
                                             row_bytes, threadIdx.x);
            return;
        }
    }
    // #851: the element layouts take the same four-cells-per-warp shape at
    // hd 64 (the 16-lane body leaves half the warp idle there). The packed
    // Q8_0 convert arm (`LAYOUT == KV_LAYOUT_Q8_0`, Q8DP4A false) keeps the
    // 16-lane body so the q8_0 control arms are unchanged.
    if constexpr (!Q8DP4A && LAYOUT != KV_LAYOUT_Q8_0) {
        if (hd == 64) {
            attn_split_1w_body_elem_4cell<LAYOUT, MAP>(q, k, v, partial, bound, 0, row0, nkv,
                                                       blockIdx.x, blockIdx.y, nh, nk, hd, scale,
                                                       pstr, row_bytes, threadIdx.x);
            return;
        }
    }
    attn_split_1w_body<LAYOUT, CAUSAL, MAP, Q8DP4A, Q8WIDE>(q, k, v, partial, bound, 0, row0, nkv,
                                            blockIdx.x, blockIdx.y, nh, nk, hd, scale, pstr,
                                            row_bytes, threadIdx.x, nullptr);
}

// #851: the split-combine kernel computes each split's max and expf weight
// once per head (32 values in shared memory) instead of independently in every
// output thread, and keeps the sequential ascending-split sums for S and each
// output dim — identical values in identical order, so the output is
// bitwise-equal to the per-thread form. Launch shape unchanged: grid (1, nh),
// block hd.
// #1185: the nt = 1 decode combine also owns the attention-output pad40
// quantize when `q8` is non-null. blockDim == hd and hd % 32 == 0, so each
// active warp is exactly one 32-element q8 block: lane j writes payload byte
// dst[4 + j], lane 0 writes the f16 scale (dst + 0) and the i32 sum
// (dst + 36). Exact max + exact integer sum + element-local rintf/clamp and
// the standalone `quantize_q8_0_pad40` expressions, so the plane is
// byte-identical by construction. `q8 == nullptr` is the unfused launch.
// `pbase` points at head `h`'s split-0 partial; `split_stride` is that layout's
// per-split stride (nh*pstr in global memory, pstr in the fused kernel's shared
// buffer). The arithmetic and the barrier sequence are unchanged.
__device__ __forceinline__ void attn_split_combine_body(
    const float* __restrict__ pbase, int split_stride,
    float* __restrict__ o, uint8_t* __restrict__ q8,
    int h, int hd, int i, int nb,
    float* s_mx, float* s_w, float* s_gmx, float* s_S
) {
    for (int sp = i; sp < ATTN_SPLITS; sp += nb)
        s_mx[sp] = pbase[(size_t)sp * split_stride];
    __syncthreads();
    if (i == 0) {
        float gmx = -INFINITY;
        for (int sp = 0; sp < ATTN_SPLITS; sp++)
            gmx = fmaxf(gmx, s_mx[sp]);
        *s_gmx = gmx;
    }
    __syncthreads();
    const float gmx = *s_gmx;
    for (int sp = i; sp < ATTN_SPLITS; sp += nb)
        s_w[sp] = expf(s_mx[sp] - gmx);
    __syncthreads();
    if (i == 0) {
        float S = 0.0f;
        for (int sp = 0; sp < ATTN_SPLITS; sp++) {
            const float* p = pbase + (size_t)sp * split_stride;
            S += p[1] * s_w[sp];
        }
        *s_S = S;
    }
    __syncthreads();
    if (i >= hd) return;
    float acc = 0.0f;
    for (int sp = 0; sp < ATTN_SPLITS; sp++) {
        const float* p = pbase + (size_t)sp * split_stride;
        acc += p[4 + i] * s_w[sp];
    }
    const float S = *s_S;
    const float out = (S > 0.0f) ? acc / S : 0.0f;
    o[h * hd + i] = out;
    if (q8 == nullptr) return;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int b = h * (hd >> 5) + warp;
    uint8_t* dst = q8 + (size_t)b * Q8PB;
    float am = fabsf(out);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float d = am / 127.0f;
    const float di = (d != 0.0f) ? 1.0f / d : 0.0f;
    int q = int(rintf(out * di));
    q = max(-128, min(127, q));
    if (lane == 0) *reinterpret_cast<__half*>(dst) = __float2half(d);
    dst[4 + lane] = uint8_t(int8_t(q));
    int s = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) *reinterpret_cast<uint32_t*>(dst + 36) = uint32_t(s);
}

__global__ void gqa_attn_split_combine(
    const float* __restrict__ partial,
    float* __restrict__ o,
    uint8_t* __restrict__ q8,
    int nh, int hd, int pstr
) {
    __shared__ float s_mx[ATTN_SPLITS];
    __shared__ float s_w[ATTN_SPLITS];
    __shared__ float s_gmx;
    __shared__ float s_S;
    const int h = blockIdx.y;
    const int i = threadIdx.x; // hd threads
    const int nb = (int)blockDim.x;
    attn_split_combine_body(
        partial + (size_t)h * pstr, nh * pstr, o, q8, h, hd, i, nb,
        s_mx, s_w, &s_gmx, &s_S);
}

// #1228: the f16 hd-128 causal incumbent decode attention in one launch. One
// block per head, one warp per split: every warp runs the incumbent 1-warp body
// into a shared partial plane, then the same combine body (including the #1185
// pad40 epilogue) reduces it in the same block. The split arithmetic, partial
// layout and combine order are the shipped ones, so the output and the pad40
// bytes are bitwise equal to gqa_attn_split_partial + gqa_attn_split_combine.
// The launcher below is called only for the Rust dispatch's incumbent-regime
// f16 hd-128 causal arm, and its block is exactly ATTN_SPLITS * 32 threads.
// hd == 128 (pstr == 132) bounds the shared partial plane.
__global__ void __launch_bounds__(ATTN_SPLITS * 32) gqa_attn_split_fused(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ o,
    uint8_t* __restrict__ q8,
    const int* __restrict__ bound,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes
) {
    __shared__ float s_partial[ATTN_SPLITS * (4 + 128)];
    __shared__ float s_mx[ATTN_SPLITS];
    __shared__ float s_w[ATTN_SPLITS];
    __shared__ float s_gmx;
    __shared__ float s_S;
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int row0, nkv;
    attn_extent<true, false>(bound, 0, 1, row0, nkv);
    attn_split_1w_body<KV_LAYOUT_F16, true, false, false, false>(
        q, k, v, nullptr, bound, 0, row0, nkv, warp, h,
        nh, nk, hd, scale, pstr, row_bytes, lane,
        s_partial + (size_t)warp * pstr);
    __syncthreads();
    attn_split_combine_body(
        s_partial, pstr, o, q8, h, hd, threadIdx.x, (int)blockDim.x,
        s_mx, s_w, &s_gmx, &s_S);
}

// ─── doc 94: batched split attention for the verify shapes (1 < nt <= 16) ────
// The greedy identity (spec-draft output token-for-token equal to sequential
// decode) requires a verify batch's attention logits to be bitwise-equal to
// the nt=1 decode path at every position. The incumbent nt>1 kernel
// (gqa_attn_f32_f16kv) walks the keys with a different reduction schedule
// than the decode split path, which flips argmax on near-ties. These batched
// variants reuse attn_split_1w_body VERBATIM (same per-token nkv =
// positions[t]+1, same 32-split chunking, same combine merge order), so a
// verify batch's partials and merged output are bitwise-equal to running the
// decode kernel at each position. Scope: the 1-warp incumbent body only —
// the rpw>=16 hybrid (nkv >= 1921) is not batched, so the identity guarantee
// covers nkv < 1921 (the batteries run at 512-640). Grid z = nt keeps the
// launch static per captured graph; per-token nkv comes from positions[t]
// device-side, so replay stays capture-safe.
// C4 S2b: still instantiated for F32/F16 only. A packed cache does **not** take
// this path (it routes to `gqa_attn_f32`), because this kernel exists for
// spec-verify's bitwise identity with sequential decode and a Q8_0 session
// refuses a draft rather than claim an unmeasured identity.
template <int LAYOUT, bool CAUSAL, bool MAP>
__global__ void gqa_attn_split_partial_bt(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* bound,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes, int nt
) {
    const int t = blockIdx.z;
    int row0, nkv;
    attn_extent<CAUSAL, MAP>(bound, t, nt, row0, nkv);
    // #851: the hd-64 element layouts keep the verify batch and the sequential
    // decode path bitwise-equal by sharing the four-cell body with it.
    if constexpr (LAYOUT != KV_LAYOUT_Q8_0) {
        if (hd == 64) {
            attn_split_1w_body_elem_4cell<LAYOUT, MAP>(
                q + (size_t)t * nh * hd, k, v,
                partial + (size_t)t * ATTN_SPLITS * nh * pstr,
                bound, t, row0, nkv,
                blockIdx.x, blockIdx.y, nh, nk, hd, scale, pstr, row_bytes, threadIdx.x);
            return;
        }
    }
    attn_split_1w_body<LAYOUT, CAUSAL, MAP, false>(
        q + (size_t)t * nh * hd, k, v,
        partial + (size_t)t * ATTN_SPLITS * nh * pstr,
        bound, t, row0, nkv,
        blockIdx.x, blockIdx.y, nh, nk, hd, scale, pstr, row_bytes, threadIdx.x, nullptr);
}

__global__ void gqa_attn_split_combine_bt(
    const float* __restrict__ partial,
    float* __restrict__ o,
    int nh, int hd, int pstr
) {
    const int t = blockIdx.z;
    const size_t base = (size_t)t * ATTN_SPLITS * nh * pstr;
    int h = blockIdx.y;
    int i = threadIdx.x;
    if (i >= hd) return;
    float gmx = -INFINITY;
    for (int sp = 0; sp < ATTN_SPLITS; sp++)
        gmx = fmaxf(gmx, partial[base + ((size_t)sp * nh + h) * pstr]);
    float S = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < ATTN_SPLITS; sp++) {
        const float* p = partial + base + ((size_t)sp * nh + h) * pstr;
        float w = expf(p[0] - gmx);
        S += p[1] * w;
        acc += p[4 + i] * w;
    }
    o[(size_t)t * nh * hd + h * hd + i] = (S > 0.0f) ? acc / S : 0.0f;
}

template <int LAYOUT>
static void launch_gqa_attn_split_batched_kv(
    const float* q, const void* k, const void* v, float* o,
    float* partial, const int* bound, int mode,
    int n_head, int n_head_kv, int hd, float scale, int pstr, size_t row_bytes, int nt,
    cudaStream_t stream
) {
    // E1b/C8b S4: `bound` is positions (causal), the [lo, hi) span, or the
    // (cell, len) runs of a `kv_map`; the mode picks the instantiation.
    // C4 S2b: instantiated for F32/F16 only — a packed cache routes to
    // `gqa_attn_f32` instead (see the dispatch cut in `cuda_backend.rs`).
    if (mode == ATTN_WIN_MAP) {
        minfer_launch_prelude("launch:gqa_attn_split_batched_kv__partial_map", "gqa_attn_split_partial_bt<LAYOUT,false,true>");
        gqa_attn_split_partial_bt<LAYOUT, false, true><<<dim3(ATTN_SPLITS, n_head, nt), minfer_launch_block("launch:gqa_attn_split_batched_kv__partial_map", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, row_bytes, nt
        );
        minfer_launch_ok("launch:gqa_attn_split_batched_kv__partial_map", "gqa_attn_split_partial_bt<LAYOUT,false,true>");
    } else if (mode == ATTN_WIN_SPAN) {
        minfer_launch_prelude("launch:gqa_attn_split_batched_kv__partial_span", "gqa_attn_split_partial_bt<LAYOUT,false,false>");
        gqa_attn_split_partial_bt<LAYOUT, false, false><<<dim3(ATTN_SPLITS, n_head, nt), minfer_launch_block("launch:gqa_attn_split_batched_kv__partial_span", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, row_bytes, nt
        );
        minfer_launch_ok("launch:gqa_attn_split_batched_kv__partial_span", "gqa_attn_split_partial_bt<LAYOUT,false,false>");
    } else {
        minfer_launch_prelude("launch:gqa_attn_split_batched_kv__partial_causal", "gqa_attn_split_partial_bt<LAYOUT,true,false>");
        gqa_attn_split_partial_bt<LAYOUT, true, false><<<dim3(ATTN_SPLITS, n_head, nt), minfer_launch_block("launch:gqa_attn_split_batched_kv__partial_causal", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, row_bytes, nt
        );
        minfer_launch_ok("launch:gqa_attn_split_batched_kv__partial_causal", "gqa_attn_split_partial_bt<LAYOUT,true,false>");
    }
    minfer_launch_prelude("launch:gqa_attn_split_batched_kv__combine", "gqa_attn_split_combine_bt");
    gqa_attn_split_combine_bt<<<dim3(1, n_head, nt), minfer_launch_block("launch:gqa_attn_split_batched_kv__combine", hd), 0, stream>>>(
        partial, o, n_head, hd, pstr
    );
    minfer_launch_ok("launch:gqa_attn_split_batched_kv__combine", "gqa_attn_split_combine_bt");
}

extern "C" int launch_gqa_attn_split_batched_f16kv(
    const float* q, const void* k, const void* v, float* o,
    float* partial, const int* bound, int mode,
    int n_head, int n_head_kv, int hd, float scale, int pstr, int nt,
    cudaStream_t stream
) {
    launch_gqa_attn_split_batched_kv<KV_LAYOUT_F16>(
        q, k, v, o, partial, bound, mode, n_head, n_head_kv, hd, scale, pstr,
        (size_t)n_head_kv * hd * 2, nt, stream);
    return 1;
}

extern "C" int launch_gqa_attn_split_batched_f32kv(
    const float* q, const void* k, const void* v, float* o,
    float* partial, const int* bound, int mode,
    int n_head, int n_head_kv, int hd, float scale, int pstr, int nt,
    cudaStream_t stream
) {
    launch_gqa_attn_split_batched_kv<KV_LAYOUT_F32>(
        q, k, v, o, partial, bound, mode, n_head, n_head_kv, hd, scale, pstr,
        (size_t)n_head_kv * hd * 4, nt, stream);
    return 1;
}

// ─── D3-4 L1: hybrid rpw dispatch for hd==128 f16-KV decode split attention ───
// D3a (reverted) built the llama fattn-vec-style 4-warp kernel and measured
// the rows-per-warp pathology: rpw = ceil(ceil(nkv/32)/4) = 26 / 13 / 1 at
// 14B @3254 / 7B @1641 / tg128 — the 32-row window idles 59-75% of lanes
// below rpw≈16 (+64% kernel at 7B @1641) while it wins at rpw=26 (73.4 →
// 62.1 µs/layer in-situ nsys, −13.9%). Dispatch (D3-4 L1, dual-kernel
// self-gating — see the f16kv launcher): BOTH kernels launch for hd==128 and
// each re-reads positions[0] per replay; exactly one is live per nkv:
//
//   rpw >= H4W_MIN_RPW (16, i.e. nkv >= 1921): this 4-warp fattn-vec-style
//   body (D3a code, probe-verified ≤1.3e-7 vs CPU; tolerance-gated class).
//   rpw <  16: the incumbent 32-thread D2-staged kernel (bitwise incumbent
//   arithmetic via the shared attn_split_1w_body device function; it
//   early-exits when this kernel owns the nkv).
//
// Running the 1-warp body inside 128-thread blocks was measured +78% kernel
// at 7B @1641 (35.4 vs 19.8 µs) — a 128-thread block caps the SM at 12
// working warps (1536/128) vs the incumbent's 24-32 — hence the dual-kernel
// form. The branch is nkv-uniform and grid/block nkv-independent, so
// CUDA-graph capture/replay is unaffected and per-nkv output stays
// deterministic. D3a numerics record: docs/CUDA_OPTIMIZATION.md §2D D3a +
// /tmp/d3/D3A_FINDINGS.md (kernel-level parity ≤1.3e-7, argmax hard gate,
// greedy 0/10 diverged).

#define H4W_NTHREADS 128 // 4 warps per block
#define H4W_MIN_RPW 16   // 4-warp body only when rows/warp amortize the window

// 8 halves (one uint4) vs two float4 Q slices -> 8-dim partial dot
__device__ __forceinline__ float h4w_dot8(const uint4 ka, const float4 q0, const float4 q1) {
    const __half2* h = reinterpret_cast<const __half2*>(&ka);
    float2 a = __half22float2(h[0]);
    float2 b = __half22float2(h[1]);
    float2 c = __half22float2(h[2]);
    float2 d = __half22float2(h[3]);
    return q0.x * a.x + q0.y * a.y + q0.z * b.x + q0.w * b.y
         + q1.x * c.x + q1.y * c.y + q1.z * d.x + q1.w * d.y;
}

// 8-lane subgroup sum (butterfly inside 8-lane segments)
__device__ __forceinline__ float h4w_subgroup_sum8(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 8);
    return v;
}

// uint4 of 8 halves -> two float4
__device__ __forceinline__ void h4w_h8_to_f8(const uint4 u, float4& f0, float4& f1) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    float2 a = __half22float2(h[0]);
    float2 b = __half22float2(h[1]);
    float2 c = __half22float2(h[2]);
    float2 d = __half22float2(h[3]);
    f0 = make_float4(a.x, a.y, b.x, b.y);
    f1 = make_float4(c.x, c.y, d.x, d.y);
}


// ─── #848: the packed Q8_0 sibling of the h4w body ──────────────────────────
// The hybrid body's lane t owns dims [16t, 16t+16). A Q8_0 block is 32 elements
// in 34 bytes (`f16 d; i8 qs[32]`), so those 16 dims are one half of exactly
// one block and share its scale. `WIDE` selects the two-16-bit-load form of
// #202 for the 16 quants; the block base is 34*k (even) and the half offset is
// 0 or 16 (even), so the 2-byte loads are always aligned.
template <bool WIDE>
__device__ __forceinline__ void h4w_kv16_q8_0_packed(
    const char* row, int elem, int ki[4], float& d
) {
    const unsigned char* blk =
        reinterpret_cast<const unsigned char*>(row) + (size_t)(elem >> 5) * Q8_0_BLOCK_BYTES;
    d = __half2float(*reinterpret_cast<const __half*>(blk));
    const unsigned char* p = blk + 2 + (elem & 31);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        if (WIDE) {
            const unsigned lo = *reinterpret_cast<const unsigned short*>(p + 4 * i);
            const unsigned hi = *reinterpret_cast<const unsigned short*>(p + 4 * i + 2);
            ki[i] = (int)(lo | (hi << 16));
        } else {
            const unsigned char* b = p + 4 * i;
            ki[i] = (int)(unsigned char)b[0] | ((int)(unsigned char)b[1] << 8) |
                    ((int)(unsigned char)b[2] << 16) | ((int)(unsigned char)b[3] << 24);
        }
    }
}

// One packed int8 quad plus its block scale -> four floats: `kv4<Q8_0>`'s
// arithmetic (`d * (signed char)q`), element for element.
__device__ __forceinline__ float4 h4w_unpack_q8_4(int q, float d) {
    return make_float4(d * (float)(signed char)(q & 0xff),
                       d * (float)(signed char)((q >> 8) & 0xff),
                       d * (float)(signed char)((q >> 16) & 0xff),
                       d * (float)(signed char)((q >> 24) & 0xff));
}

// The same 16 quants as four float4s (the V load and the convert-arm K load).
template <bool WIDE>
__device__ __forceinline__ void h4w_v16_q8_0_packed(
    const char* row, int elem, float4& f0, float4& f1, float4& f2, float4& f3
) {
    int ki[4];
    float d;
    h4w_kv16_q8_0_packed<WIDE>(row, elem, ki, d);
    f0 = h4w_unpack_q8_4(ki[0], d);
    f1 = h4w_unpack_q8_4(ki[1], d);
    f2 = h4w_unpack_q8_4(ki[2], d);
    f3 = h4w_unpack_q8_4(ki[3], d);
}

// Pack four f32 query values into one little-endian int8 quad for `__dp4a`:
// the #186 per-block query quantize, here over a lane's 16-dim half-block.
__device__ __forceinline__ int h4w_q8_0_pack4(const float4 qv, float qid) {
    const signed char c0 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(qv.x * qid)));
    const signed char c1 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(qv.y * qid)));
    const signed char c2 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(qv.z * qid)));
    const signed char c3 = (signed char)(int)fminf(127.0f, fmaxf(-128.0f, rintf(qv.w * qid)));
    return ((int)(unsigned char)c0) | ((int)(unsigned char)c1 << 8) |
           ((int)(unsigned char)c2 << 16) | ((int)(unsigned char)c3 << 24);
}

template <bool MAP>
__device__ __forceinline__ void attn_split_h4w_body(
    const float* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    float* __restrict__ partial,
    const int* __restrict__ bound, int qt,
    int row0, int nkv, int sp, int h,
    int nh, int nk, int hd, float scale, int pstr
) {
    const int gqa = nh / nk;
    const int hk = h / gqa;
    const size_t stride_kv = (size_t)nk * hd;

    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;  // warp id
    const int t = lane & 7;          // 16-dim slice (hd=128 -> 8 slices)
    const int g = lane >> 3;         // row slot within a 4-row pass

    // Same device-side range split as the 1-warp kernel (identical [sp] rows,
    // so the combine sees the same split partitioning).
    const int chunk = (nkv + ATTN_SPLITS - 1) / ATTN_SPLITS;
    const int lo = sp * chunk;
    const int hi = min(nkv, lo + chunk);
    // Balanced contiguous stripes: warp w owns rows [lo + w*rpw, +rpw).
    const int rpw = (chunk + 3) >> 2;
    const int wlo = lo + w * rpw;
    const int wend = min(hi, wlo + rpw);

    // Q slice dims [16t, 16t+16): replicated across the 4 subgroups of the
    // warp (llama keeps the same per-thread Q copy per subgroup).
    const float4* qp = reinterpret_cast<const float4*>(q + (size_t)h * hd + 16 * t);
    const float4 qc0 = qp[0], qc1 = qp[1], qc2 = qp[2], qc3 = qp[3];

    // Finite mx base: exp(-INF - base) == 0 exactly, and exp(base - base) == 1
    // for idle warps — no NaN paths anywhere (the old kernel reached the same
    // states by skipping its loop; here empty stripes keep the base).
    float mx = -1e38f;
    float S = 0.0f;
    float4 oc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 oc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 oc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 oc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ float probs[H4W_NTHREADS]; // per-warp 32-float prob stage
    float* pw = probs + w * 32;

    for (int b = wlo; b < wend; b += 32) {
        const int wl = min(32, wend - b); // rows in this window (warp-uniform)
        float kq = -INFINITY;             // this lane's row score
        float mx_new = mx;
        const int np = min(8, wl);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            if (p >= np) break;
            const int row = b + g * 8 + p;
            float d = 0.0f;
            if (row < wend) {
                const __half* krow =
                    k + (size_t)kv_cell<MAP>(bound, qt, row0, row) * stride_kv + hk * hd + 16 * t;
                const uint4 ka = *reinterpret_cast<const uint4*>(krow);
                const uint4 kb = *reinterpret_cast<const uint4*>(krow + 8);
                d = h4w_dot8(ka, qc0, qc1) + h4w_dot8(kb, qc2, qc3);
            }
            // The subgroup reduce runs for ALL lanes: a shfl_sync with the full
            // mask deadlocks when subgroups diverge on row validity (found by
            // the standalone probe at nkv=3), so the guard selects the score
            // AFTER the reduction.
            float s = h4w_subgroup_sum8(d) * scale;
            if (row >= wend) s = -INFINITY;
            mx_new = fmaxf(mx_new, s);
            if (t == p) kq = s; // lane (g,t) keeps subgroup g's row (g,p)
        }
        // Cross-subgroup window max (llama: offsets nthreads_KQ..WARP_SIZE).
        #pragma unroll
        for (int off = 8; off < 32; off <<= 1)
            mx_new = fmaxf(mx_new, __shfl_xor_sync(0xFFFFFFFFu, mx_new, off));
        const float wsc = expf(mx - mx_new); // one rescale per 32-row window
        mx = mx_new;
        kq = expf(kq - mx); // invalid rows: kq=-INF -> exact 0
        S = S * wsc + kq;
        oc0.x *= wsc; oc0.y *= wsc; oc0.z *= wsc; oc0.w *= wsc;
        oc1.x *= wsc; oc1.y *= wsc; oc1.z *= wsc; oc1.w *= wsc;
        oc2.x *= wsc; oc2.y *= wsc; oc2.z *= wsc; oc2.w *= wsc;
        oc3.x *= wsc; oc3.y *= wsc; oc3.z *= wsc; oc3.w *= wsc;
        __syncwarp();                    // previous window's prob reads done
        pw[lane] = kq;                   // prob of row b + g*8 + t
        __syncwarp();
        // V accumulation: 8 passes of 4 rows, subgroup g on row b+4p+g; every
        // lane multiplies its 16-dim slice (4 redundant copies per warp,
        // summed in the epilogue). Loads are predicated off for rows past the
        // window end — their staged prob is 0 AND the KV bytes behind them are
        // never written, so both the load and the FMA must be masked.
        const int nvp = min(8, (wl + 3) >> 2);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            if (p >= nvp) break;
            const int row = b + 4 * p + g;
            const float pr = pw[4 * p + g];
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = v0, v2 = v0, v3 = v0;
            if (row < wend) {
                const __half* vrow =
                    v + (size_t)kv_cell<MAP>(bound, qt, row0, row) * stride_kv + hk * hd + 16 * t;
                h4w_h8_to_f8(*reinterpret_cast<const uint4*>(vrow), v0, v1);
                h4w_h8_to_f8(*reinterpret_cast<const uint4*>(vrow + 8), v2, v3);
            }
            oc0.x += pr * v0.x; oc0.y += pr * v0.y; oc0.z += pr * v0.z; oc0.w += pr * v0.w;
            oc1.x += pr * v1.x; oc1.y += pr * v1.y; oc1.z += pr * v1.z; oc1.w += pr * v1.w;
            oc2.x += pr * v2.x; oc2.y += pr * v2.y; oc2.z += pr * v2.z; oc2.w += pr * v2.w;
            oc3.x += pr * v3.x; oc3.y += pr * v3.y; oc3.z += pr * v3.z; oc3.w += pr * v3.w;
        }
    }

    // ── block epilogue: LSE-merge the 4 warp states, write ONE partial ──
    // (w,g) copy of dim d lands at vkq_s[w*512 + g*128 + d]: lane (g,t) stores
    // dims [16t,+16) at offset w*512 + g*128 + 16t, so the final per-dim sum
    // is a stride-128 walk — bank-conflict-free across threads.
    __shared__ __align__(16) float vkq_s[4 * 512];
    __shared__ float mx_sh[4];
    __shared__ float s_sh[4];
    float Sw = warp_reduce_sum(S);
    if (lane == 0) {
        mx_sh[w] = mx;
        s_sh[w] = Sw;
    }
    __syncthreads();
    const float gmax = fmaxf(fmaxf(mx_sh[0], mx_sh[1]), fmaxf(mx_sh[2], mx_sh[3]));
    const float wsc = expf(mx - gmax); // idle warp: exp(-1e38 - gmax) == 0
    oc0.x *= wsc; oc0.y *= wsc; oc0.z *= wsc; oc0.w *= wsc;
    oc1.x *= wsc; oc1.y *= wsc; oc1.z *= wsc; oc1.w *= wsc;
    oc2.x *= wsc; oc2.y *= wsc; oc2.z *= wsc; oc2.w *= wsc;
    oc3.x *= wsc; oc3.y *= wsc; oc3.z *= wsc; oc3.w *= wsc;
    float* vs = vkq_s + (w * 512 + g * 128 + 16 * t);
    reinterpret_cast<float4*>(vs)[0] = oc0;
    reinterpret_cast<float4*>(vs)[1] = oc1;
    reinterpret_cast<float4*>(vs)[2] = oc2;
    reinterpret_cast<float4*>(vs)[3] = oc3;
    __syncthreads();
    float* dst = partial + ((size_t)sp * nh + h) * pstr;
    const int tid = threadIdx.x;
    if (tid < hd) {
        float acc = 0.0f;
        #pragma unroll
        for (int w2 = 0; w2 < 4; w2++)
            #pragma unroll
            for (int g2 = 0; g2 < 4; g2++)
                acc += vkq_s[w2 * 512 + g2 * 128 + tid];
        dst[4 + tid] = acc;
    }
    if (tid == 0) {
        float st = 0.0f;
        #pragma unroll
        for (int w2 = 0; w2 < 4; w2++)
            st += s_sh[w2] * expf(mx_sh[w2] - gmax);
        dst[0] = gmax;
        dst[1] = st;
    }
}

// D3-4 L1: 4-warp fattn-vec-style body in its own kernel; live only when
// rpw >= H4W_MIN_RPW (the incumbent 32-thread kernel owns smaller rpw — see
// the f16kv launcher for the dual-kernel dispatch rationale). All-exit
// otherwise; the branch is nkv-uniform (positions[0] is launch-wide), so
// CUDA-graph capture/replay stays correct and per-nkv output is deterministic.
template <bool CAUSAL, bool MAP>
__global__ void __launch_bounds__(H4W_NTHREADS, 8)
gqa_attn_split_partial_hybrid(
    const float* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    float* __restrict__ partial,
    const int* bound,
    int nh, int nk, int hd, float scale, int pstr
) {
    int row0, nkv;
    attn_extent<CAUSAL, MAP>(bound, 0, 1, row0, nkv);
    const int chunk = (nkv + ATTN_SPLITS - 1) / ATTN_SPLITS;
    if (((chunk + 3) >> 2) < H4W_MIN_RPW) return;
    attn_split_h4w_body<MAP>(q, k, v, partial, bound, 0, row0, nkv, blockIdx.x, blockIdx.y,
                             nh, nk, hd, scale, pstr);
}

// ─── #848: the packed Q8_0 sibling of the hybrid body ───────────────────────
// Same geometry, split range, subgroup reductions, window loop and 4-warp LSE
// epilogue as `attn_split_h4w_body`; only the K/V loads differ (Q8_0 blocks:
// 16 dims = one half-block per lane, f16 scale + int8 quants). `Q8DP4A` keeps
// #186's integer K dot (per-block query quantize, `__dp4a`, one `d_q * d_k`
// multiply); `Q8WIDE` keeps #202's two-16-bit-load form for the quants. The
// output is the same one-partial-per-(split, head) layout the combine reads.
template <bool MAP, bool Q8DP4A, bool Q8WIDE>
__device__ __forceinline__ void attn_split_h4w_body_q8_0(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* __restrict__ bound, int qt,
    int row0, int nkv, int sp, int h,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes
) {
    const int gqa = nh / nk;
    const int hk = h / gqa;

    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;  // warp id
    const int t = lane & 7;          // 16-dim slice (hd=128 -> 8 slices)
    const int g = lane >> 3;         // row slot within a 4-row pass
    const int elem = hk * hd + 16 * t;

    // Same device-side range split as the 1-warp kernel (identical [sp] rows,
    // so the combine sees the same split partitioning).
    const int chunk = (nkv + ATTN_SPLITS - 1) / ATTN_SPLITS;
    const int lo = sp * chunk;
    const int hi = min(nkv, lo + chunk);
    // Balanced contiguous stripes: warp w owns rows [lo + w*rpw, +rpw).
    const int rpw = (chunk + 3) >> 2;
    const int wlo = lo + w * rpw;
    const int wend = min(hi, wlo + rpw);

    // Q slice dims [16t, 16t+16): replicated across the 4 subgroups of the
    // warp (llama keeps the same per-thread Q copy per subgroup).
    const float4* qp = reinterpret_cast<const float4*>(q + (size_t)h * hd + 16 * t);
    const float4 qc0 = qp[0], qc1 = qp[1], qc2 = qp[2], qc3 = qp[3];

    // #186's per-block query quantization over the lane's 16 dims. The 32-dim
    // block is split between the two lanes t=2b and t=2b+1 of the same
    // subgroup, so one xor-1 shuffle gives both the block's amax.
    int qk[4] = {0, 0, 0, 0};
    float qscale = 0.0f;
    if (Q8DP4A) {
        float amax = fmaxf(fmaxf(fabsf(qc0.x), fabsf(qc0.y)),
                           fmaxf(fabsf(qc0.z), fabsf(qc0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qc1.x), fabsf(qc1.y)),
                                 fmaxf(fabsf(qc1.z), fabsf(qc1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qc2.x), fabsf(qc2.y)),
                                 fmaxf(fabsf(qc2.z), fabsf(qc2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qc3.x), fabsf(qc3.y)),
                                 fmaxf(fabsf(qc3.z), fabsf(qc3.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
        qscale = amax / 127.0f;
        const float qid = (qscale != 0.0f) ? (1.0f / qscale) : 0.0f;
        qk[0] = h4w_q8_0_pack4(qc0, qid);
        qk[1] = h4w_q8_0_pack4(qc1, qid);
        qk[2] = h4w_q8_0_pack4(qc2, qid);
        qk[3] = h4w_q8_0_pack4(qc3, qid);
    }

    // Finite mx base: exp(-INF - base) == 0 exactly, and exp(base - base) == 1
    // for idle warps — no NaN paths anywhere (the same choice as the f16 body).
    float mx = -1e38f;
    float S = 0.0f;
    float4 oc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 oc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 oc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 oc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ float probs[H4W_NTHREADS]; // per-warp 32-float prob stage
    float* pw = probs + w * 32;

    for (int b = wlo; b < wend; b += 32) {
        const int wl = min(32, wend - b); // rows in this window (warp-uniform)
        float kq = -INFINITY;             // this lane's row score
        float mx_new = mx;
        const int np = min(8, wl);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            if (p >= np) break;
            const int row = b + g * 8 + p;
            float d = 0.0f;
            if (row < wend) {
                const char* krow =
                    kv_row(k, (long long)kv_cell<MAP>(bound, qt, row0, row), row_bytes);
                if (Q8DP4A) {
                    int ki[4];
                    float kd;
                    h4w_kv16_q8_0_packed<Q8WIDE>(krow, elem, ki, kd);
                    int acc = __dp4a(qk[0], ki[0], 0);
                    acc = __dp4a(qk[1], ki[1], acc);
                    acc = __dp4a(qk[2], ki[2], acc);
                    acc = __dp4a(qk[3], ki[3], acc);
                    d = (float)acc * (qscale * kd);
                } else {
                    float4 k0, k1, k2, k3;
                    h4w_v16_q8_0_packed<Q8WIDE>(krow, elem, k0, k1, k2, k3);
                    d = qc0.x * k0.x + qc0.y * k0.y + qc0.z * k0.z + qc0.w * k0.w
                      + qc1.x * k1.x + qc1.y * k1.y + qc1.z * k1.z + qc1.w * k1.w
                      + qc2.x * k2.x + qc2.y * k2.y + qc2.z * k2.z + qc2.w * k2.w
                      + qc3.x * k3.x + qc3.y * k3.y + qc3.z * k3.z + qc3.w * k3.w;
                }
            }
            // The subgroup reduce runs for ALL lanes (a full-mask shfl_sync
            // deadlocks when subgroups diverge on row validity); the guard
            // selects the score AFTER the reduction.
            float s = h4w_subgroup_sum8(d) * scale;
            if (row >= wend) s = -INFINITY;
            mx_new = fmaxf(mx_new, s);
            if (t == p) kq = s; // lane (g,t) keeps subgroup g's row (g,p)
        }
        // Cross-subgroup window max.
        #pragma unroll
        for (int off = 8; off < 32; off <<= 1)
            mx_new = fmaxf(mx_new, __shfl_xor_sync(0xFFFFFFFFu, mx_new, off));
        const float wsc = expf(mx - mx_new); // one rescale per 32-row window
        mx = mx_new;
        kq = expf(kq - mx); // invalid rows: kq=-INF -> exact 0
        S = S * wsc + kq;
        oc0.x *= wsc; oc0.y *= wsc; oc0.z *= wsc; oc0.w *= wsc;
        oc1.x *= wsc; oc1.y *= wsc; oc1.z *= wsc; oc1.w *= wsc;
        oc2.x *= wsc; oc2.y *= wsc; oc2.z *= wsc; oc2.w *= wsc;
        oc3.x *= wsc; oc3.y *= wsc; oc3.z *= wsc; oc3.w *= wsc;
        __syncwarp();                    // previous window's prob reads done
        pw[lane] = kq;                   // prob of row b + g*8 + t
        __syncwarp();
        const int nvp = min(8, (wl + 3) >> 2);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            if (p >= nvp) break;
            const int row = b + 4 * p + g;
            const float pr = pw[4 * p + g];
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = v0, v2 = v0, v3 = v0;
            if (row < wend) {
                const char* vrow =
                    kv_row(v, (long long)kv_cell<MAP>(bound, qt, row0, row), row_bytes);
                h4w_v16_q8_0_packed<Q8WIDE>(vrow, elem, v0, v1, v2, v3);
            }
            oc0.x += pr * v0.x; oc0.y += pr * v0.y; oc0.z += pr * v0.z; oc0.w += pr * v0.w;
            oc1.x += pr * v1.x; oc1.y += pr * v1.y; oc1.z += pr * v1.z; oc1.w += pr * v1.w;
            oc2.x += pr * v2.x; oc2.y += pr * v2.y; oc2.z += pr * v2.z; oc2.w += pr * v2.w;
            oc3.x += pr * v3.x; oc3.y += pr * v3.y; oc3.z += pr * v3.z; oc3.w += pr * v3.w;
        }
    }

    // ── block epilogue: LSE-merge the 4 warp states, write ONE partial ──
    // Same layout as the f16 body: (w,g) copy of dim d lands at
    // vkq_s[w*512 + g*128 + d]; the final per-dim sum is a stride-128 walk.
    __shared__ __align__(16) float vkq_s[4 * 512];
    __shared__ float mx_sh[4];
    __shared__ float s_sh[4];
    float Sw = warp_reduce_sum(S);
    if (lane == 0) {
        mx_sh[w] = mx;
        s_sh[w] = Sw;
    }
    __syncthreads();
    const float gmax = fmaxf(fmaxf(mx_sh[0], mx_sh[1]), fmaxf(mx_sh[2], mx_sh[3]));
    const float wsc = expf(mx - gmax); // idle warp: exp(-1e38 - gmax) == 0
    oc0.x *= wsc; oc0.y *= wsc; oc0.z *= wsc; oc0.w *= wsc;
    oc1.x *= wsc; oc1.y *= wsc; oc1.z *= wsc; oc1.w *= wsc;
    oc2.x *= wsc; oc2.y *= wsc; oc2.z *= wsc; oc2.w *= wsc;
    oc3.x *= wsc; oc3.y *= wsc; oc3.z *= wsc; oc3.w *= wsc;
    float* vs = vkq_s + (w * 512 + g * 128 + 16 * t);
    reinterpret_cast<float4*>(vs)[0] = oc0;
    reinterpret_cast<float4*>(vs)[1] = oc1;
    reinterpret_cast<float4*>(vs)[2] = oc2;
    reinterpret_cast<float4*>(vs)[3] = oc3;
    __syncthreads();
    float* dst = partial + ((size_t)sp * nh + h) * pstr;
    const int tid = threadIdx.x;
    if (tid < hd) {
        float acc = 0.0f;
        #pragma unroll
        for (int w2 = 0; w2 < 4; w2++)
            #pragma unroll
            for (int g2 = 0; g2 < 4; g2++)
                acc += vkq_s[w2 * 512 + g2 * 128 + tid];
        dst[4 + tid] = acc;
    }
    if (tid == 0) {
        float st = 0.0f;
        #pragma unroll
        for (int w2 = 0; w2 < 4; w2++)
            st += s_sh[w2] * expf(mx_sh[w2] - gmax);
        dst[0] = gmax;
        dst[1] = st;
    }
}

// #848: the packed sibling of `gqa_attn_split_partial_hybrid`; live only when
// rpw >= H4W_MIN_RPW (nkv >= 1921) at hd == 128, and only launched for hd 128.
template <bool CAUSAL, bool MAP, bool Q8DP4A, bool Q8WIDE>
__global__ void __launch_bounds__(H4W_NTHREADS, 8)
gqa_attn_split_partial_hybrid_q8_0(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ partial,
    const int* bound,
    int nh, int nk, int hd, float scale, int pstr, size_t row_bytes
) {
    int row0, nkv;
    attn_extent<CAUSAL, MAP>(bound, 0, 1, row0, nkv);
    const int chunk = (nkv + ATTN_SPLITS - 1) / ATTN_SPLITS;
    if (((chunk + 3) >> 2) < H4W_MIN_RPW) return;
    attn_split_h4w_body_q8_0<MAP, Q8DP4A, Q8WIDE>(
        q, k, v, partial, bound, 0, row0, nkv, blockIdx.x, blockIdx.y,
        nh, nk, hd, scale, pstr, row_bytes);
}

// C4 S2b: the general kernel is the one a packed cache uses for every nt > 1
// (the verify band and prefill — see the dispatch cuts in the plan). `LAYOUT` +
// `row_bytes` select the load; the softmax/reduction schedule is untouched, so
// F32 keeps its pre-C4 instruction stream byte for byte.
template <int LAYOUT, bool CAUSAL, bool MAP>
__global__ void gqa_attn_f32(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ o,
    const int* bound,
    int nh, int nk, int hd,
    float scale, size_t row_bytes, int nt
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= nt || h >= nh) return;

    int row0, nkv;
    attn_extent<CAUSAL, MAP>(bound, t, nt, row0, nkv);
    int gqa = nh / nk;
    int hk = h / gqa;
    int ne_q = nh * hd;

    const float* qhead = q + t * ne_q + h * hd;
    float* ohead = o + t * ne_q + h * hd;

    int tid = threadIdx.x;
    int hd4 = hd / 4;
    const float4* q4 = reinterpret_cast<const float4*>(qhead);

    // Online softmax with persistent accumulators
    const int NE = 2;
    const int C = WARP * NE;

    float mx = -INFINITY;
    float S = 0.0f;
    float4 oc[32];
    #pragma unroll
    for (int i = 0; i < hd4; i++) oc[i] = make_float4(0, 0, 0, 0);

    for (int batch = 0; batch < nkv; batch += C) {
        float s0 = -INFINITY, s1 = -INFINITY;
        int kv0 = batch + tid * NE;
        int kv1 = kv0 + 1;

        if (kv0 < nkv) {
            // C4 S2b: `kv_row` + `kv4<LAYOUT>` — the same 4-element groups the
            // old `float4*` walk named, addressed in bytes so a packed cell works.
            const char* krow = kv_row(k, kv_cell<MAP>(bound, t, row0, kv0), row_bytes);
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 qv = q4[i], kvv = kv4<LAYOUT>(krow, hk * hd + i * 4);
                d += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
            }
            s0 = d * scale;
        }
        if (kv1 < nkv) {
            const char* krow = kv_row(k, kv_cell<MAP>(bound, t, row0, kv1), row_bytes);
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 qv = q4[i], kvv = kv4<LAYOUT>(krow, hk * hd + i * 4);
                d += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
            }
            s1 = d * scale;
        }

        float batch_mx = fmaxf(s0, s1);
        // Warp-level max reduction
        for (int off = 16; off > 0; off >>= 1)
            batch_mx = fmaxf(batch_mx, __shfl_xor_sync(0xFFFFFFFF, batch_mx, off));
        float new_mx = fmaxf(mx, batch_mx);
        float corr = expf(mx - new_mx);

        float e0 = expf(s0 - new_mx);
        float e1 = expf(s1 - new_mx);

        #pragma unroll
        for (int i = 0; i < hd4; i++) oc[i].x *= corr, oc[i].y *= corr, oc[i].z *= corr, oc[i].w *= corr;
        S *= corr;

        if (kv0 < nkv) {
            const char* vrow = kv_row(v, kv_cell<MAP>(bound, t, row0, kv0), row_bytes);
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 vv = kv4<LAYOUT>(vrow, hk * hd + i * 4);
                oc[i].x += e0 * vv.x; oc[i].y += e0 * vv.y;
                oc[i].z += e0 * vv.z; oc[i].w += e0 * vv.w;
            }
        }
        if (kv1 < nkv) {
            const char* vrow = kv_row(v, kv_cell<MAP>(bound, t, row0, kv1), row_bytes);
            #pragma unroll
            for (int i = 0; i < hd4; i++) {
                float4 vv = kv4<LAYOUT>(vrow, hk * hd + i * 4);
                oc[i].x += e1 * vv.x; oc[i].y += e1 * vv.y;
                oc[i].z += e1 * vv.z; oc[i].w += e1 * vv.w;
            }
        }
        S += e0 + e1;
        mx = new_mx;
    }

    // Warp-level reduction of S and oc
    S = warp_reduce_sum(S);
    #pragma unroll
    for (int i = 0; i < hd4; i++) {
        oc[i].x = warp_reduce_sum(oc[i].x);
        oc[i].y = warp_reduce_sum(oc[i].y);
        oc[i].z = warp_reduce_sum(oc[i].z);
        oc[i].w = warp_reduce_sum(oc[i].w);
    }

    float inv = (S > 0.0f) ? (1.0f / S) : 0.0f;
    float4* o4 = reinterpret_cast<float4*>(ohead);
    #pragma unroll
    for (int i = 0; i < hd4; i++) {
        o4[i].x = oc[i].x * inv;
        o4[i].y = oc[i].y * inv;
        o4[i].z = oc[i].z * inv;
        o4[i].w = oc[i].w * inv;
    }
}

// #141/#162: the #147 checked-launch helpers are defined further down (with the
// MMQ launchers); their C++-linkage forward declarations live at the top of this
// file, before the first launch site.

// ====================================================================
// extern "C" launch wrappers (called from Rust via FFI)
// ====================================================================

extern "C" {

void launch_gqa_attn_f32_f16kv(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode,
    int n_head, int n_head_kv, int hd,
    float scale, int nt, cudaStream_t stream
) {
    int block_sz = 32; // one warp per (token, head)
    dim3 block(block_sz, 1, 1);
    dim3 grid(nt, n_head, 1);
    // C8b S4: the window mode picks the instantiation, so the causal path keeps
    // its pre-E1 instruction stream (E1b's rule, now three modes).
    switch (mode) {
        case ATTN_WIN_MAP:
            minfer_launch_prelude("launch:gqa_attn_f32_f16kv__map", "gqa_attn_f32_f16kv<false,true>");
            gqa_attn_f32_f16kv<false, true><<<grid, minfer_launch_block("launch:gqa_attn_f32_f16kv__map", block), 0, stream>>>(
                q, (__half*)k, (__half*)v, o, bound,
                n_head, n_head_kv, hd, scale, nt);
            minfer_launch_ok("launch:gqa_attn_f32_f16kv__map", "gqa_attn_f32_f16kv<false,true>");
            break;
        case ATTN_WIN_SPAN:
            minfer_launch_prelude("launch:gqa_attn_f32_f16kv__span", "gqa_attn_f32_f16kv<false,false>");
            gqa_attn_f32_f16kv<false, false><<<grid, minfer_launch_block("launch:gqa_attn_f32_f16kv__span", block), 0, stream>>>(
                q, (__half*)k, (__half*)v, o, bound,
                n_head, n_head_kv, hd, scale, nt);
            minfer_launch_ok("launch:gqa_attn_f32_f16kv__span", "gqa_attn_f32_f16kv<false,false>");
            break;
        default:
            minfer_launch_prelude("launch:gqa_attn_f32_f16kv__causal", "gqa_attn_f32_f16kv<true,false>");
            gqa_attn_f32_f16kv<true, false><<<grid, minfer_launch_block("launch:gqa_attn_f32_f16kv__causal", block), 0, stream>>>(
                q, (__half*)k, (__half*)v, o, bound,
                n_head, n_head_kv, hd, scale, nt);
            minfer_launch_ok("launch:gqa_attn_f32_f16kv__causal", "gqa_attn_f32_f16kv<true,false>");
            break;
    }
}

void launch_gqa_attn_split_f16kv(
    const float* q, const void* k, const void* v, float* o,
    float* partial, const int* bound, int mode,
    int n_head, int n_head_kv, int hd,
    float scale, int pstr, uint8_t* q8, int regime, cudaStream_t stream
) {
    // D3-4 L1: hd == 128 (Qwen2.5/Qwen3 decode shapes) dual-kernel
    // self-gating dispatch on rpw = ceil(ceil(nkv/ATTN_SPLITS)/4):
    // rpw >= H4W_MIN_RPW (nkv >= 1921) -> the 4-warp fattn-vec-style kernel;
    // rpw < 16 -> the incumbent 32-thread D2-staged kernel. Both launches are
    // static (grid/block nkv-independent), so CUDA-graph capture/replay is
    // unaffected; each kernel re-reads positions[0] on every replay and
    // exactly one is live for the current nkv (the rpw branch is
    // nkv-uniform). Running the 1-warp body inside 128-thread blocks caps the
    // SM at 12 working warps (1536/128) and measured +78% kernel at 7B @1641
    // (35.4 vs 19.8 us, nsys), hence the dual-kernel form.
    //
    // #1200: `regime` lets the host launch only the live sibling once it knows
    // nkv. Causal decode announces max(position)+1 through
    // `GraphAllocator::fill_input_i32` (the #862 plane-row hint) and the
    // backend passes 1 for nkv < H4W_MIN_NKV (incumbent only) or 2 for
    // nkv >= H4W_MIN_NKV (hybrid only); 0 keeps the dual self-gating launch for
    // an unknown hint, explicit windows and the direct kernel drivers. The
    // regime is baked into a captured graph, so the backend invalidates a
    // capture whose regime no longer matches the positions bound
    // (`CapturedGraph::attn_regime`). Other head dims (incl. the hd=8 parity
    // fixtures) keep the single incumbent launch (rpw_gate=0).
    // C8b S4: `mode` selects the window instantiation (causal / span / map). The
    // hybrid's rpw gate reads `nkv` off the window, which this path resolves for
    // its single query, so the branch stays launch-wide for all three modes.
    if (hd == 128) {
        // Any value other than 1/2 falls back to the dual self-gating launch.
        const int r = (regime == 1 || regime == 2) ? regime : 0;
        const int want_incumbent = (r != 2);
        const int want_hybrid = (r != 1);
        // Regime 1 already proved rpw < H4W_MIN_RPW on the host, so its
        // incumbent launch drops the self-gate; regime 0 keeps it.
        const int inc_gate = (r == 0) ? H4W_MIN_RPW : 0;
        if (mode == ATTN_WIN_MAP) {
            if (want_incumbent) {
                minfer_launch_prelude("launch:gqa_attn_split_f16kv__map_h4w", "gqa_attn_split_partial<KV_LAYOUT_F16,false,true>");
                gqa_attn_split_partial<KV_LAYOUT_F16, false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__map_h4w", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2, inc_gate);
                minfer_launch_ok("launch:gqa_attn_split_f16kv__map_h4w", "gqa_attn_split_partial<KV_LAYOUT_F16,false,true>");
            }
            if (want_hybrid) {
                minfer_launch_prelude("launch:gqa_attn_split_f16kv__hybrid_map", "gqa_attn_split_partial_hybrid<false,true>");
                gqa_attn_split_partial_hybrid<false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__hybrid_map", H4W_NTHREADS), 0, stream>>>(
                    q, (const __half*)k, (const __half*)v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr);
                minfer_launch_ok("launch:gqa_attn_split_f16kv__hybrid_map", "gqa_attn_split_partial_hybrid<false,true>");
            }
        } else if (mode == ATTN_WIN_SPAN) {
            if (want_incumbent) {
                minfer_launch_prelude("launch:gqa_attn_split_f16kv__span_h4w", "gqa_attn_split_partial<KV_LAYOUT_F16,false,false>");
                gqa_attn_split_partial<KV_LAYOUT_F16, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__span_h4w", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2, inc_gate);
                minfer_launch_ok("launch:gqa_attn_split_f16kv__span_h4w", "gqa_attn_split_partial<KV_LAYOUT_F16,false,false>");
            }
            if (want_hybrid) {
                minfer_launch_prelude("launch:gqa_attn_split_f16kv__hybrid_span", "gqa_attn_split_partial_hybrid<false,false>");
                gqa_attn_split_partial_hybrid<false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__hybrid_span", H4W_NTHREADS), 0, stream>>>(
                    q, (const __half*)k, (const __half*)v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr);
                minfer_launch_ok("launch:gqa_attn_split_f16kv__hybrid_span", "gqa_attn_split_partial_hybrid<false,false>");
            }
        } else {
            if (want_incumbent) {
                minfer_launch_prelude("launch:gqa_attn_split_f16kv__causal_h4w", "gqa_attn_split_partial<KV_LAYOUT_F16,true,false>");
                gqa_attn_split_partial<KV_LAYOUT_F16, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__causal_h4w", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2, inc_gate);
                minfer_launch_ok("launch:gqa_attn_split_f16kv__causal_h4w", "gqa_attn_split_partial<KV_LAYOUT_F16,true,false>");
            }
            if (want_hybrid) {
                minfer_launch_prelude("launch:gqa_attn_split_f16kv__hybrid_causal", "gqa_attn_split_partial_hybrid<true,false>");
                gqa_attn_split_partial_hybrid<true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__hybrid_causal", H4W_NTHREADS), 0, stream>>>(
                    q, (const __half*)k, (const __half*)v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr);
                minfer_launch_ok("launch:gqa_attn_split_f16kv__hybrid_causal", "gqa_attn_split_partial_hybrid<true,false>");
            }
        }
    } else if (mode == ATTN_WIN_MAP) {
        minfer_launch_prelude("launch:gqa_attn_split_f16kv__map", "gqa_attn_split_partial<KV_LAYOUT_F16,false,true>");
        gqa_attn_split_partial<KV_LAYOUT_F16, false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__map", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2, 0);
        minfer_launch_ok("launch:gqa_attn_split_f16kv__map", "gqa_attn_split_partial<KV_LAYOUT_F16,false,true>");
    } else if (mode == ATTN_WIN_SPAN) {
        minfer_launch_prelude("launch:gqa_attn_split_f16kv__span", "gqa_attn_split_partial<KV_LAYOUT_F16,false,false>");
        gqa_attn_split_partial<KV_LAYOUT_F16, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__span", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2, 0);
        minfer_launch_ok("launch:gqa_attn_split_f16kv__span", "gqa_attn_split_partial<KV_LAYOUT_F16,false,false>");
    } else {
        minfer_launch_prelude("launch:gqa_attn_split_f16kv__causal", "gqa_attn_split_partial<KV_LAYOUT_F16,true,false>");
        gqa_attn_split_partial<KV_LAYOUT_F16, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__causal", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2, 0);
        minfer_launch_ok("launch:gqa_attn_split_f16kv__causal", "gqa_attn_split_partial<KV_LAYOUT_F16,true,false>");
    }
    minfer_launch_prelude("launch:gqa_attn_split_f16kv__combine", "gqa_attn_split_combine");
    gqa_attn_split_combine<<<dim3(1, n_head), minfer_launch_block("launch:gqa_attn_split_f16kv__combine", hd), 0, stream>>>(
        partial, o, q8, n_head, hd, pstr
    );
    minfer_launch_ok("launch:gqa_attn_split_f16kv__combine", "gqa_attn_split_combine");
}

// #1228: one-launch fused f16 hd-128 causal incumbent decode attention.
void launch_gqa_attn_split_f16kv_fused(
    const float* q, const void* k, const void* v, float* o,
    const int* bound,
    int n_head, int n_head_kv, int hd,
    float scale, int pstr, uint8_t* q8, cudaStream_t stream
) {
    minfer_launch_prelude("launch:gqa_attn_split_f16kv_fused", "gqa_attn_split_fused");
    gqa_attn_split_fused<<<dim3(n_head), minfer_launch_block("launch:gqa_attn_split_f16kv_fused", ATTN_SPLITS * 32), 0, stream>>>(
        q, k, v, o, q8, bound,
        n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 2);
    minfer_launch_ok("launch:gqa_attn_split_f16kv_fused", "gqa_attn_split_fused");
}

void launch_gqa_attn_split_f32kv(
    const float* q, const void* k, const void* v, float* o,
    float* partial, const int* bound, int mode,
    int n_head, int n_head_kv, int hd,
    float scale, int pstr, uint8_t* q8, cudaStream_t stream
) {
    if (mode == ATTN_WIN_MAP) {
        minfer_launch_prelude("launch:gqa_attn_split_f32kv__map", "gqa_attn_split_partial<KV_LAYOUT_F32,false,true>");
        gqa_attn_split_partial<KV_LAYOUT_F32, false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f32kv__map", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 4, 0);
        minfer_launch_ok("launch:gqa_attn_split_f32kv__map", "gqa_attn_split_partial<KV_LAYOUT_F32,false,true>");
    } else if (mode == ATTN_WIN_SPAN) {
        minfer_launch_prelude("launch:gqa_attn_split_f32kv__span", "gqa_attn_split_partial<KV_LAYOUT_F32,false,false>");
        gqa_attn_split_partial<KV_LAYOUT_F32, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f32kv__span", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 4, 0);
        minfer_launch_ok("launch:gqa_attn_split_f32kv__span", "gqa_attn_split_partial<KV_LAYOUT_F32,false,false>");
    } else {
        minfer_launch_prelude("launch:gqa_attn_split_f32kv__causal", "gqa_attn_split_partial<KV_LAYOUT_F32,true,false>");
        gqa_attn_split_partial<KV_LAYOUT_F32, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_f32kv__causal", 32), 0, stream>>>(
            q, k, v, partial, bound,
            n_head, n_head_kv, hd, scale, pstr, (size_t)n_head_kv * hd * 4, 0);
        minfer_launch_ok("launch:gqa_attn_split_f32kv__causal", "gqa_attn_split_partial<KV_LAYOUT_F32,true,false>");
    }
    minfer_launch_prelude("launch:gqa_attn_split_f32kv__combine", "gqa_attn_split_combine");
    gqa_attn_split_combine<<<dim3(1, n_head), minfer_launch_block("launch:gqa_attn_split_f32kv__combine", hd), 0, stream>>>(
        partial, o, q8, n_head, hd, pstr
    );
    minfer_launch_ok("launch:gqa_attn_split_f32kv__combine", "gqa_attn_split_combine");
}

// C4 S2b: the packed decode path. One 1-warp split-K launch per window mode, with
// `rpw_gate = 0` — the hybrid 4-warp body (`attn_split_h4w_body`) takes
// `const __half*` and is not converted, so it is not offered for a packed cell.
// `row_bytes` is `KvFormat::Q8_0.row_bytes(nkt)` (whole f32 words).
//
// #186: the K dot is accumulated in `int` (`__dp4a`, see
// `kv4_q8_0_packed`/`attn_split_1w_body<...,Q8DP4A>`) instead of the
// convert-based `kv4<Q8_0>` load. `dp4a` is the caller's answer, resolved once per
// process on the Rust side (`cuda::q8_kv_dp4a_enabled`, `MINFER_NO_DP4A_Q8_KV=1`
// for the incumbent arm) and passed as a value so a captured decode graph cannot
// see it change.
//
// #202: `wide` is the second, independent arm — the K and V four-quant groups are
// fetched with two 16-bit loads instead of four byte loads (`q8_0_load4_wide`),
// which halves the L1 request count for the same bytes. It is only meaningful on
// the `dp4a` arm (the packed accessor); the convert arm keeps its byte loads for
// the V side and only differs in arithmetic. `cuda::q8_kv_wide_enabled`
// (`MINFER_NO_Q8_KV_WIDE=1` for the incumbent byte-load control) is resolved once
// per process for the same captured-graph reason as `dp4a`.
//
// #1201: the packed launcher obeys the host nkv regime exactly like the f16 one
// (#1200): at hd == 128, regime 1 launches only the 1-warp body and regime 2
// only the packed hybrid, so the dead sibling's self-gating launch disappears;
// 0 keeps the dual launch and every other head dim keeps the single 1-warp
// launch. The live kernel is the same instantiation, so outputs stay bitwise.
void launch_gqa_attn_split_q8_0(
    const float* q, const void* k, const void* v, float* o,
    float* partial, const int* bound, int mode,
    int n_head, int n_head_kv, int hd,
    float scale, int pstr, size_t row_bytes, int dp4a, int wide, uint8_t* q8,
    int regime, cudaStream_t stream
) {
    // #1201: `regime` mirrors the f16 launcher's #1200 argument. At hd == 128
    // the host passes 1 (nkv < H4W_MIN_NKV, incumbent only) or 2 (nkv >=
    // H4W_MIN_NKV, hybrid only) from the #862 positions bound; 0 keeps the
    // dual self-gating launch for an unknown bound, explicit windows and the
    // direct kernel drivers, and any other head dim ignores it.
    const int r = (hd == 128 && (regime == 1 || regime == 2)) ? regime : 0;
    const int want_incumbent = (r != 2);
    const int want_hybrid = (r != 1);
    // #848: hd == 128 arms the rpw gate on the 1-warp launch and adds the
    // packed hybrid launch below; every other head dim keeps `rpw_gate = 0`.
    // Regime 1 already proved rpw < H4W_MIN_RPW on the host, so its 1-warp
    // launch drops the self-gate; regime 0 keeps it.
    const int gate = (hd == 128) ? ((r == 0) ? H4W_MIN_RPW : 0) : 0;
    if (want_incumbent) {
        if (mode == ATTN_WIN_MAP) {
            if (dp4a && wide) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__map_wide", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,true,true,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, false, true, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__map_wide", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__map_wide", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,true,true,true>");
            } else if (dp4a) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__map_dp4a", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,true,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, false, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__map_dp4a", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__map_dp4a", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,true,true>");
            } else {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__map", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__map", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__map", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,true>");
            }
        } else if (mode == ATTN_WIN_SPAN) {
            if (dp4a && wide) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__span_wide", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,false,true,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, false, false, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__span_wide", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__span_wide", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,false,true,true>");
            } else if (dp4a) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__span_dp4a", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,false,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, false, false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__span_dp4a", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__span_dp4a", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,false,true>");
            } else {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__span", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,false>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__span", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__span", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,false,false>");
            }
        } else {
            if (dp4a && wide) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__causal_wide", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,true,false,true,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, true, false, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__causal_wide", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__causal_wide", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,true,false,true,true>");
            } else if (dp4a) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__causal_dp4a", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,true,false,true>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, true, false, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__causal_dp4a", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__causal_dp4a", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,true,false,true>");
            } else {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__causal", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,true,false>");
                gqa_attn_split_partial<KV_LAYOUT_Q8_0, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__causal", 32), 0, stream>>>(
                    q, k, v, partial, bound,
                    n_head, n_head_kv, hd, scale, pstr, row_bytes, gate);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__causal", "gqa_attn_split_partial<KV_LAYOUT_Q8_0,true,false>");
            }
        }
    }

    // #848: at hd == 128 the packed cell gets the same 4-warp hybrid geometry
    // as the f16 arm. Both partial kernels launch with static grids and
    // self-gate on the device-side nkv (`rpw = ceil(ceil(nkv/32)/4) >= 16`);
    // the 1-warp launch above carries `rpw_gate = H4W_MIN_RPW` and exits before
    // touching anything when the hybrid owns the nkv. The variant dispatch
    // mirrors the 1-warp one so `MINFER_NO_DP4A_Q8_KV` / `MINFER_NO_Q8_KV_WIDE`
    // keep one geometry. hd 64 and other head dims keep the single 1-warp launch.
    if (hd == 128 && want_hybrid) {
        if (mode == ATTN_WIN_MAP) {
            if (dp4a && wide) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_map_wide", "gqa_attn_split_partial_hybrid_q8_0<false,true,true,true>");
                gqa_attn_split_partial_hybrid_q8_0<false, true, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_map_wide", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_map_wide", "gqa_attn_split_partial_hybrid_q8_0<false,true,true,true>");
            } else if (dp4a) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_map_dp4a", "gqa_attn_split_partial_hybrid_q8_0<false,true,true,false>");
                gqa_attn_split_partial_hybrid_q8_0<false, true, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_map_dp4a", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_map_dp4a", "gqa_attn_split_partial_hybrid_q8_0<false,true,true,false>");
            } else {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_map", "gqa_attn_split_partial_hybrid_q8_0<false,true,false,false>");
                gqa_attn_split_partial_hybrid_q8_0<false, true, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_map", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_map", "gqa_attn_split_partial_hybrid_q8_0<false,true,false,false>");
            }
        } else if (mode == ATTN_WIN_SPAN) {
            if (dp4a && wide) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_span_wide", "gqa_attn_split_partial_hybrid_q8_0<false,false,true,true>");
                gqa_attn_split_partial_hybrid_q8_0<false, false, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_span_wide", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_span_wide", "gqa_attn_split_partial_hybrid_q8_0<false,false,true,true>");
            } else if (dp4a) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_span_dp4a", "gqa_attn_split_partial_hybrid_q8_0<false,false,true,false>");
                gqa_attn_split_partial_hybrid_q8_0<false, false, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_span_dp4a", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_span_dp4a", "gqa_attn_split_partial_hybrid_q8_0<false,false,true,false>");
            } else {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_span", "gqa_attn_split_partial_hybrid_q8_0<false,false,false,false>");
                gqa_attn_split_partial_hybrid_q8_0<false, false, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_span", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_span", "gqa_attn_split_partial_hybrid_q8_0<false,false,false,false>");
            }
        } else {
            if (dp4a && wide) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_causal_wide", "gqa_attn_split_partial_hybrid_q8_0<true,false,true,true>");
                gqa_attn_split_partial_hybrid_q8_0<true, false, true, true><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_causal_wide", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_causal_wide", "gqa_attn_split_partial_hybrid_q8_0<true,false,true,true>");
            } else if (dp4a) {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_causal_dp4a", "gqa_attn_split_partial_hybrid_q8_0<true,false,true,false>");
                gqa_attn_split_partial_hybrid_q8_0<true, false, true, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_causal_dp4a", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_causal_dp4a", "gqa_attn_split_partial_hybrid_q8_0<true,false,true,false>");
            } else {
                minfer_launch_prelude("launch:gqa_attn_split_q8_0__hybrid_causal", "gqa_attn_split_partial_hybrid_q8_0<true,false,false,false>");
                gqa_attn_split_partial_hybrid_q8_0<true, false, false, false><<<dim3(ATTN_SPLITS, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__hybrid_causal", H4W_NTHREADS), 0, stream>>>(
                    q, k, v, partial, bound, n_head, n_head_kv, hd, scale, pstr, row_bytes);
                minfer_launch_ok("launch:gqa_attn_split_q8_0__hybrid_causal", "gqa_attn_split_partial_hybrid_q8_0<true,false,false,false>");
            }
        }
    }

    minfer_launch_prelude("launch:gqa_attn_split_q8_0__combine", "gqa_attn_split_combine");
    gqa_attn_split_combine<<<dim3(1, n_head), minfer_launch_block("launch:gqa_attn_split_q8_0__combine", hd), 0, stream>>>(
        partial, o, q8, n_head, hd, pstr
    );
    minfer_launch_ok("launch:gqa_attn_split_q8_0__combine", "gqa_attn_split_combine");
}

// C4 S2b: the general nt > 1 kernel, now layout-tagged. `row_bytes` is the
// packed cell's byte width under Q8_0 and `nk * hd * {4,2}` under f32/f16.
void launch_gqa_attn_f32(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode, int layout, int nh, int nk, int hd,
    float scale, size_t row_bytes, int nt, cudaStream_t stream
) {
    dim3 block(WARP, 1, 1); // 32 threads per block (1 warp)
    dim3 grid(nt, nh, 1);
    // #162: one source site (`gqa_attn_f32`), nine instantiations. The kernel
    // name is stringized from the macro arguments, so the report names the exact
    // `gqa_attn_f32<layout,causal,map>` the dispatch picked. Required: the sticky
    // makes `execute_node` return `Err` on a failed launch.
    #define GQA_F32_LAYOUT_CASE(L, C, M) \
        do { \
            const char* const kn = "gqa_attn_f32<" #L "," #C "," #M ">"; \
            minfer_launch_prelude("launch:gqa_attn_f32", kn); \
            gqa_attn_f32<L, C, M><<<grid, minfer_launch_block("launch:gqa_attn_f32", block), 0, stream>>>( \
                q, k, v, o, bound, nh, nk, hd, scale, row_bytes, nt); \
            minfer_launch_ok("launch:gqa_attn_f32", kn); \
        } while (0)
    switch (layout) {
        case KV_LAYOUT_F32:
            if (mode == ATTN_WIN_MAP) GQA_F32_LAYOUT_CASE(KV_LAYOUT_F32, false, true);
            else if (mode == ATTN_WIN_SPAN) GQA_F32_LAYOUT_CASE(KV_LAYOUT_F32, false, false);
            else GQA_F32_LAYOUT_CASE(KV_LAYOUT_F32, true, false);
            break;
        case KV_LAYOUT_F16:
            if (mode == ATTN_WIN_MAP) GQA_F32_LAYOUT_CASE(KV_LAYOUT_F16, false, true);
            else if (mode == ATTN_WIN_SPAN) GQA_F32_LAYOUT_CASE(KV_LAYOUT_F16, false, false);
            else GQA_F32_LAYOUT_CASE(KV_LAYOUT_F16, true, false);
            break;
        default:
            if (mode == ATTN_WIN_MAP) GQA_F32_LAYOUT_CASE(KV_LAYOUT_Q8_0, false, true);
            else if (mode == ATTN_WIN_SPAN) GQA_F32_LAYOUT_CASE(KV_LAYOUT_Q8_0, false, false);
            else GQA_F32_LAYOUT_CASE(KV_LAYOUT_Q8_0, true, false);
            break;
    }
    #undef GQA_F32_LAYOUT_CASE
}
}


// ─── #223 pre-warm entry for this translation unit ───────────────────────────
// This file owns the template instantiations, so the address-taking must
// happen here (a cross-TU template reference is nvcc #20280-D and can fail
// to link).
extern "C" void minfer_prewarm_attention_decode_kernels(void) {
    cudaFuncAttributes a;
    MINFER_PREWARM_ONE(a, (gqa_attn_f32_f16kv<true, false>));
    MINFER_PREWARM_ONE(a, (gqa_attn_f32_f16kv<false, false>));
    MINFER_PREWARM_ONE(a, (gqa_attn_f32_f16kv<false, true>));
}
