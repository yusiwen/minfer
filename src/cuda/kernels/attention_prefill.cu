// src/cuda/kernels/attention_prefill.cu — CUDA kernel source for minfer (issue #263 step 2).
//
// Includes the shared declarations/helpers from `common.cuh`; the
// launchers below live in the translation unit that instantiates the
// kernels they launch (no `-rdc`, no cross-TU template reference).
#include "common.cuh"

extern "C" {

// ─── 8n: FA-style prefill attention (staged KV) ─────────────────────────
// The legacy gqa_attn_f32_f16kv launches one block per (token, head): K is
// re-read per token per head (7B @2K: ~132 GB per layer) and the hd-wide
// accumulator lives in registers (float4 oc[32] = 128 regs → spills). It
// measured 176 ms per layer (76% of the whole 2K prefill). This kernel
// tiles the q dimension: one block per (128-token q tile, head), K/V tiles
// staged in shared memory, QK^T on tensor cores, online softmax with the
// O accumulator in shared memory. K traffic drops to ~0.8 GB per layer.
//
// The tile is f16 whatever the cache holds: `LAYOUT` picks the staging —
// `KV_LAYOUT_F16` copies halves with 16-byte `cp.async` chunks, and #144 item 3's
// `KV_LAYOUT_Q8_0` dequantizes each packed 32-element block into the same tile
// (one 16-byte smem store per 8 elements). Everything after staging — the
// tensor-core QK^T, the fragment-resident softmax and P·V — is layout-blind.
//
// Shared layout (dynamic, ~35 KB — opt-in via cudaFuncSetAttribute):
//   Qs [FA_TQ*hd] f16   q tile (scale folded in, f16 for the tensor-core QK^T)
//   Ks [FA_TKV*hd] f16   K tile      Vs [FA_TKV*hd] f16  V tile
// S and P live entirely in wmma accumulator fragments (FAP2 register-resident
// softmax — NO Sf/Pf shared round trip, no m/l/alpha shared arrays). Each warp
// owns a full 16-query-row block x all FA_TKV KV columns, so the online softmax
// (per-row max/sum on the fragments) and the P·V contraction (build the f16
// A-operand from the scaled fragments in place) are both warp-local.
#define FA_TQ 128
#define FA_TKV 32
// #865: the f16 arm's tile buffers (record 120), per head dim and measured: the
// deeper rotation wins at hd 128 (3 buffers, -2.8%) and is flat-to-worse at hd 64
// (2 buffers, its record-118 shape). One authority, because the kernel's NBUF, the
// launcher's shared-memory size and the hd-128 opt-in must agree.
#define FA_NBUF_F16_HD128 3
#define FA_NBUF_F16_HD64 2
// #865 item 2: one warp per 16 query rows, so the block's thread count follows the
// tile (2 threads per query row, i.e. 8 warps at FA_TQ = 128). The tile serves
// twice as many queries per staged K/V byte and per __syncthreads() as the
// original 64, at the same warps per SM (one 8-warp block instead of two 4-warp).
#define FA_NT (FA_TQ * 2)

// P3: K/V tile staging (16B cp.async chunks; rows beyond kv_end zero-filled).
// It is **synchronous**, not double-buffered: one Ks/Vs pair, and the k-loop
// retires the group (`cp.async.wait_group 0` + `__syncthreads`) before the tile
// is read, so each tile's DRAM latency is paid once per KV tile inside the
// block's serial k-loop (#860 — the earlier text claimed a double buffer that
// was never in the kernel). The packed arm (`LAYOUT == KV_LAYOUT_Q8_0`) cannot
// cp.async at all: a Q8_0 block has to be dequantized before it can be a
// tensor-core operand, so its staging is a synchronous load/scale/convert on the
// same critical path, repeated once per query tile (#858 prices it at +45% of an
// hd-128 launch).
}

template <bool MAP, int LAYOUT>
__device__ __forceinline__ void fa_stage_kv_async(
    const void* __restrict__ kv_kbase, const void* __restrict__ kv_vbase,
    __half* Ks, __half* Vs, const int* __restrict__ bound, int mt,
    int kt, int kv_end,
    int hk, int hd, int stride_kv, int sstr, int tid, int nthreads,
    size_t row_bytes
) {
    // C8b S4: `p` is a linear window index, which the contiguous modes take as the
    // arena row itself and the map mode resolves through the runs. `mt` is the
    // tile's widest window, so its run list names every index this tile stages
    // (row past `kv_end` are stored zero-length by the size-0 cp.async below, so
    // their address is never read).
    if (LAYOUT == KV_LAYOUT_Q8_0) {
        // #144 item 3: a packed cell cannot be `cp.async`'d — a Q8_0 block's 32
        // quants must be dequantized before they can be a tensor-core operand —
        // so the packed staging is a synchronous load/scale/convert of 8
        // elements (one 16 B smem store) at a time. The rows past `kv_end` are
        // zero-filled through the same store, exactly like the f16 arm's
        // zero-length cp.async. `row_bytes` is the packed cell width
        // (`KvFormat::Q8_0.row_bytes(nkt)`), the same byte stride every other
        // packed kernel addresses a cell with.
        const uint4 z4 = make_uint4(0, 0, 0, 0);
        for (int c = tid; c < FA_TKV * hd / 8; c += nthreads) {
            int r = (c * 8) / hd, d = (c * 8) % hd;
            const int p = kt + r;
            const int row = kv_cell<MAP>(bound, mt, 0, p);
            if (p < kv_end) {
                kv8_q8_0(Ks + r * sstr + d, kv_row(kv_kbase, row, row_bytes), hk * hd + d);
                kv8_q8_0(Vs + r * sstr + d, kv_row(kv_vbase, row, row_bytes), hk * hd + d);
            } else {
                *reinterpret_cast<uint4*>(Ks + r * sstr + d) = z4;
                *reinterpret_cast<uint4*>(Vs + r * sstr + d) = z4;
            }
        }
        return;
    }
    const __half* __restrict__ k = reinterpret_cast<const __half*>(kv_kbase);
    const __half* __restrict__ v = reinterpret_cast<const __half*>(kv_vbase);
#if __CUDA_ARCH__ >= 800
    for (int c = tid; c < FA_TKV * hd / 8; c += nthreads) {
        int r = (c * 8) / hd, d = (c * 8) % hd;
        const int p = kt + r;
        bool full = p < kv_end;
        const int row = kv_cell<MAP>(bound, mt, 0, p);
        unsigned kd = (unsigned)__cvta_generic_to_shared(Ks + r * sstr + d);
        unsigned vd = (unsigned)__cvta_generic_to_shared(Vs + r * sstr + d);
        int sz = full ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(kd),
                     "l"(k + (size_t)row * stride_kv + hk * hd + d), "r"(sz));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(vd),
                     "l"(v + (size_t)row * stride_kv + hk * hd + d), "r"(sz));
    }
#else
    // pre-sm80: synchronous staging (sm_75 stays a build target)
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    for (int i = tid * 8; i < FA_TKV * hd; i += nthreads * 8) {
        int r = i / hd, d = i % hd;
        const int p = kt + r;
        const int row = kv_cell<MAP>(bound, mt, 0, p);
        uint4 kk4, vv4;
        if (p < kv_end) {
            kk4 = *reinterpret_cast<const uint4*>(&k[(size_t)row * stride_kv + hk * hd + d]);
            vv4 = *reinterpret_cast<const uint4*>(&v[(size_t)row * stride_kv + hk * hd + d]);
        } else {
            kk4 = z4;
            vv4 = z4;
        }
        *reinterpret_cast<uint4*>(&Ks[r * sstr + d]) = kk4;
        *reinterpret_cast<uint4*>(&Vs[r * sstr + d]) = vv4;
    }
#endif
}

// #845: `HD` is a template parameter, not a runtime argument. The tile
// arithmetic (one 16-wide tensor-core column block per output fragment, `NOB` of
// them), the padded smem stride and the per-token strides (`nh * HD`,
// `nk * HD`) are all fixed by the head dimension, so a runtime `hd` could only
// have been a way for the two to disagree. hd 64 and hd 128 are the two shapes
// the supported models use — the same pair Metal's `prefill_flash_enabled`
// accepts — and the launcher refuses anything else.
template <bool CAUSAL, bool MAP, int LAYOUT, int HD, bool Q8OUT = false, bool SKIP_F32 = false,
          bool PAD40OUT = false, bool PAD40TAIL = false>
__global__ void fa_prefill_kv(
    const float* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    float* __restrict__ o,
    const int* __restrict__ bound,
    int nh, int nk,
    float scale,
    int nt,
    size_t row_bytes,
    uint8_t* __restrict__ yq,
    uint32_t* __restrict__ ys,
    int nktile,
    int kdr
) {
    static_assert(!SKIP_F32 || Q8OUT, "SKIP_F32 requires the Q8OUT epilogue");
    static_assert(!PAD40OUT || Q8OUT, "PAD40OUT requires the Q8OUT staging epilogue");
    static_assert(!PAD40OUT || (CAUSAL && !MAP),
                  "PAD40OUT is instantiated for the causal prefill only");
    static_assert(!PAD40TAIL || (PAD40OUT && CAUSAL && !MAP && !SKIP_F32),
                  "PAD40TAIL is the mode-1 tail-chunk prefill only");
    extern __shared__ __align__(256) uint8_t smem[];
    constexpr int hd = HD;
    constexpr int NOB = HD / 16; // O fragments: 4 at hd 64, 8 at hd 128
    // #1005: the f32 output stage keeps a +4-float row padding so consecutive
    // rows land on different bank groups. A packed hd-stride stage puts every
    // row on the same bank group.
    constexpr int OSTR = HD + 4;
    // Padded smem row stride: a row is hd halves — 128 B at hd 64 and 256 B at
    // hd 128 — and both are ≡ 0 mod 32 banks, which makes every wmma ldmatrix
    // row land on the same bank group (8-way conflict per load). +8 halves
    // (144 B / 272 B) shifts each row by 4 banks.
    const int sstr = hd + 8;
    // #865: the f16 arm keeps THREE K/V tile buffers and prefetches two tiles ahead
    // (record 120's profile: the kernel is latency-bound at one resident block per
    // SM, 26% of its stall cycles on the L1TEX scoreboard the staging waits on and
    // 11% on `__syncthreads`). The rotation also removes the trailing barrier: the
    // prefetch is issued *after* this tile's compute and lands in the buffer the
    // *previous* iteration read, which every warp has already left by the barrier
    // at the top of this one — so one barrier per 32-key tile instead of two.
    //
    // The footprint is affordable at the 128-row tile: the block count is set by
    // registers (256 threads at 128-132 registers = 33.5 K of the 65,536 file, one
    // block) and the three buffers are 87,040 B at hd 128 / 46,080 B at hd 64,
    // inside the 102,400 B per-SM budget. hd 64 stays under the 48 KiB default cap.
    //
    // The packed arm cannot prefetch: its staging is a synchronous dequant
    // (#858/#862 move that into the once-per-layer plane), not a copy, so it keeps
    // one pair and the stage-then-wait shape.
    constexpr int NBUF = (LAYOUT == KV_LAYOUT_F16)
                             ? (HD == 128 ? FA_NBUF_F16_HD128 : FA_NBUF_F16_HD64)
                             : 1;
    __half* Qs = reinterpret_cast<__half*>(smem);
    __half* Kb = Qs + FA_TQ * sstr;                 // NBUF tile rows
    __half* Vb = Kb + NBUF * FA_TKV * sstr;

    const int tq0 = blockIdx.x * FA_TQ;
    const int h = blockIdx.y;
    const int gqa = nh / nk;
    const int hk = h / gqa;
    const int ne_q = nh * hd;
    const int stride_kv = nk * hd;
    const int tid = threadIdx.x; // FA_NT = 2 * FA_TQ

    // load q tile (scale folded in) as f16
    for (int i = tid; i < FA_TQ * hd; i += FA_NT) {
        int r = i / hd, d = i % hd;
        int t = tq0 + r;
        float qv = (t < nt) ? q[(size_t)t * ne_q + h * hd + d] * scale : 0.0f;
        Qs[r * sstr + d] = __float2half(qv);
    }
    __syncthreads();

    const int last_t = min(nt - 1, tq0 + FA_TQ - 1);
    // E1b: the staged extent is tile-wide, so the window is taken tile-wide too
    // (min lo, max hi) and the per-row mask trims it exactly. A query tile must
    // therefore not span two sequences — E2's composition keeps a sequence's
    // tokens contiguous, and the CPU path carries no such constraint.
    // CAUSAL is the pre-E1 expression, unchanged.
    int kv_end, win_lo, mt = tq0;
    if (MAP) {
        // C8b S4: a map window's key set is a *prefix* of the sequence's address
        // space, so the tile's staged extent is its largest window (`win_lo` 0) and
        // the per-row limit below is that window's row count. `mt` is the query
        // that owns the widest one: every other query's run list is a prefix of it
        // (a query tile must not span two sequences — E1b's precondition, which the
        // span path already relies on for its tile-wide min/max).
        kv_end = 0;
        win_lo = 0;
        for (int t = tq0; t <= last_t; t++) {
            const int n = attn_map_nkv(bound, t);
            if (n > kv_end) {
                kv_end = n;
                mt = t;
            }
        }
    } else if (CAUSAL) {
        kv_end = bound[last_t] + 1;
        win_lo = 0;
    } else {
        kv_end = 0;
        win_lo = bound[tq0];
        for (int t = tq0; t <= last_t; t++) {
            kv_end = max(kv_end, bound[nt + t]);
            win_lo = min(win_lo, bound[t]);
        }
    }
    const bool tile_full = (tq0 + FA_TQ <= nt); // all 64 O rows in-bounds

    // FAP2 decomposition: 8 warps (FA_NT = 256 threads), warp wm owns a full
    // 16-query-row block x all FA_TKV KV columns. S lives in registers (wmma accumulators) and
    // is softmaxed in place; P (the scaled S) is converted f32->f16 into the A
    // fragment of P@V, so the S/P shared round trip and its bank conflicts are
    // gone entirely. m/l/alpha are register-resident (per lane, 2 rows).
    using namespace nvcuda;
    const int warp = tid >> 5; // 0..FA_TQ/16-1
    const int wm = warp;       // 16-query-row block
    const int lane = tid & 31;
    const int l = lane & 3;
    const int r0 = lane >> 2;      // fragment local row 0 (0..7)
    const int r1 = r0 + 8;         // fragment local row 1
    const int row0 = wm * 16 + r0; // block-local query row
    const int row1 = wm * 16 + r1;
    const int c0 = 2 * l;          // fragment col group (2l, 2l+1, 2l+8, 2l+9)
    const int t0 = tq0 + row0, t1 = tq0 + row1;
    // E1b: the per-row limit is *exclusive*. Causal (`bound` is `positions`)
    // keeps the pre-E1 expression `positions[t] + 1`; with an explicit span
    // (`bound` is `[lo, hi)` pairs) the limit is the window's `hi = bound[nt+t]`.
    // Using `bound[t]` there read the window's `lo`, so every row kept only the
    // `lo` column: prefill of any non-zero-start sequence silently attended to a
    // single row (token 0 looked right because its window *is* that row).
    // C8b S4: a map's limit is its window's *row count* — the mask below compares
    // `gcol` against the packed index space the staging walks, not an absolute cell.
    const int qlim0 =
        (t0 < nt) ? (MAP ? attn_map_nkv(bound, t0) : (CAUSAL ? bound[t0] + 1 : bound[nt + t0])) : 0;
    const int qlim1 =
        (t1 < nt) ? (MAP ? attn_map_nkv(bound, t1) : (CAUSAL ? bound[t1] + 1 : bound[nt + t1])) : 0;

    // O accumulator: P@V over the head dimension, 16 output columns per
    // fragment (NOB = hd/16: 4 at hd 64, 8 at hd 128), one 16-row block per warp.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NOB];
#pragma unroll
    for (int ob = 0; ob < NOB; ob++) wmma::fill_fragment(acc[ob], 0.0f);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int kt0 = CAUSAL ? 0 : (win_lo / FA_TKV) * FA_TKV;
    // #865: `PREF = NBUF - 1` tiles are staged before the loop and each iteration
    // retires only the group *before* its own, so `PREF` copies stay in flight
    // while the maths runs. The prefetch for tile kt + PREF goes in *after* the
    // compute, into the buffer the previous iteration read — every warp has left
    // that read by the barrier at the top of this iteration, which is why the
    // rotation needs one `__syncthreads()` per tile and the single-buffer arm (the
    // packed layouts) still needs its trailing one.
    constexpr int PREF = NBUF - 1;
    if (NBUF >= 2 && kt0 < kv_end) {
        for (int p = 0; p < PREF; p++) {
            const int kp = kt0 + p * FA_TKV;
            if (kp >= kv_end) break;
            fa_stage_kv_async<MAP, LAYOUT>(k, v, Kb + p * FA_TKV * sstr, Vb + p * FA_TKV * sstr,
                                           bound, mt, kp, kv_end, hk, hd, stride_kv, sstr, tid,
                                           FA_NT, row_bytes);
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n");
#endif
        }
    }
    int bidx = 0;
    for (int kt = kt0; kt < kv_end; kt += FA_TKV) {
        // stage K/V tile (padded stride, zero-filled beyond kv_end)
        if (NBUF == 3) {
#if __CUDA_ARCH__ >= 800
            // Two prefetches are in flight: retire this tile's group, keep the one
            // the previous iteration put behind it (and, on the last tile, none).
            if (kt + FA_TKV < kv_end) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
#endif
        } else if (NBUF == 2) {
            // The hd-64 shape keeps the record-118/119 scheme, which measured better
            // there: prefetch one tile at the top (the trailing barrier below is what
            // makes the write safe) and retire its own group immediately.
            const int nxt = kt + FA_TKV;
            __half* Kn = Kb + ((bidx + 1) % 2) * FA_TKV * sstr;
            __half* Vn = Vb + ((bidx + 1) % 2) * FA_TKV * sstr;
#if __CUDA_ARCH__ >= 800
            if (nxt < kv_end) {
                fa_stage_kv_async<MAP, LAYOUT>(k, v, Kn, Vn, bound, mt, nxt, kv_end, hk, hd,
                                               stride_kv, sstr, tid, FA_NT, row_bytes);
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
#else
            if (nxt < kv_end) {
                fa_stage_kv_async<MAP, LAYOUT>(k, v, Kn, Vn, bound, mt, nxt, kv_end, hk, hd,
                                               stride_kv, sstr, tid, FA_NT, row_bytes);
            }
#endif
        } else {
            fa_stage_kv_async<MAP, LAYOUT>(k, v, Kb, Vb, bound, mt, kt, kv_end, hk, hd, stride_kv,
                                           sstr, tid, FA_NT, row_bytes);
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
#endif
        }
        __syncthreads();
        const __half* Ks = Kb + bidx * FA_TKV * sstr;
        const __half* Vs = Vb + bidx * FA_TKV * sstr;

        // S = Q · K^T via wmma (reduction over hd), this warp's full row block.
        // fc[0] = kv cols [0,16), fc[1] = [16, FA_TKV) of this tile.
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[FA_TKV / 16];
#pragma unroll
        for (int cc = 0; cc < FA_TKV / 16; cc++) wmma::fill_fragment(fc[cc], 0.0f);
        for (int d = 0; d < hd; d += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[FA_TKV / 16];
#pragma unroll
            for (int cc = 0; cc < FA_TKV / 16; cc++)
                wmma::load_matrix_sync(fb[cc], &Ks[cc * 16 * sstr + d], sstr);
            wmma::load_matrix_sync(fa, &Qs[wm * 16 * sstr + d], sstr);
#pragma unroll
            for (int cc = 0; cc < FA_TKV / 16; cc++)
                wmma::mma_sync(fc[cc], fa, fb[cc], fc[cc]);
        }
        __syncthreads();

        // Fragment-resident online softmax. Each lane holds fragment rows r0/r1
        // at cols c0, c0+1, c0+8, c0+9 in every fc[cc]; the 4 lanes (l=0..3)
        // sharing a row hold all FA_TKV columns. Within-lane reduce over the
        // fragments, then __shfl_xor over offsets 1,2 (the 4-lane group).
        float sm[FA_TKV / 16 * 4], sm1_[FA_TKV / 16 * 4]; // per (cc, quad)
        int gcol[FA_TKV / 16 * 4];
#pragma unroll
        for (int cc = 0; cc < FA_TKV / 16; cc++) {
            int quad = cc * 4;
            sm[quad + 0] = fc[cc].x[0];  sm[quad + 1] = fc[cc].x[1];
            sm[quad + 2] = fc[cc].x[4];  sm[quad + 3] = fc[cc].x[5];
            sm1_[quad + 0] = fc[cc].x[2]; sm1_[quad + 1] = fc[cc].x[3];
            sm1_[quad + 2] = fc[cc].x[6]; sm1_[quad + 3] = fc[cc].x[7];
            gcol[quad + 0] = kt + cc * 16 + c0;     gcol[quad + 1] = kt + cc * 16 + c0 + 1;
            gcol[quad + 2] = kt + cc * 16 + c0 + 8; gcol[quad + 3] = kt + cc * 16 + c0 + 9;
        }
        float mnew0 = -INFINITY, mnew1 = -INFINITY;
#pragma unroll
        for (int q = 0; q < FA_TKV / 16 * 4; q++) {
            // valid = causal (kv <= query pos) AND within the stored KV range
            // (rows >= kv_end are zero-staged and must NOT contribute).
            bool v0 = (gcol[q] < qlim0) && (gcol[q] < kv_end) && (CAUSAL || gcol[q] >= win_lo);
            bool v1 = (gcol[q] < qlim1) && (gcol[q] < kv_end) && (CAUSAL || gcol[q] >= win_lo);
            if (v0) mnew0 = fmaxf(mnew0, sm[q]);
            if (v1) mnew1 = fmaxf(mnew1, sm1_[q]);
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            mnew0 = fmaxf(mnew0, __shfl_xor_sync(0xffffffffu, mnew0, off));
            mnew1 = fmaxf(mnew1, __shfl_xor_sync(0xffffffffu, mnew1, off));
        }
        const int fresh0 = (m0 == -INFINITY);
        const int fresh1 = (m1 == -INFINITY);
        float a0 = fresh0 ? 0.0f : __expf(m0 - mnew0);
        float a1 = fresh1 ? 0.0f : __expf(m1 - mnew1);
        if (mnew0 == -INFINITY) a0 = 1.0f;
        if (mnew1 == -INFINITY) a1 = 1.0f;
        float p0[FA_TKV / 16 * 4], p1[FA_TKV / 16 * 4];
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int q = 0; q < FA_TKV / 16 * 4; q++) {
            p0[q] = ((gcol[q] < qlim0) && (gcol[q] < kv_end) && (CAUSAL || gcol[q] >= win_lo))
                        ? __expf(sm[q] - mnew0) : 0.0f;
            p1[q] = ((gcol[q] < qlim1) && (gcol[q] < kv_end) && (CAUSAL || gcol[q] >= win_lo))
                        ? __expf(sm1_[q] - mnew1) : 0.0f;
            sum0 += p0[q]; sum1 += p1[q];
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
        }
        if (mnew0 != -INFINITY) m0 = mnew0;
        if (mnew1 != -INFINITY) m1 = mnew1;
        l0 = l0 * a0 + sum0; l1 = l1 * a1 + sum1;
        const float aa0 = (mnew0 == -INFINITY) ? 1.0f : a0;
        const float aa1 = (mnew1 == -INFINITY) ? 1.0f : a1;

        // rescale O fragments by the per-row alpha (x[0,1,4,5] -> row r0,
        // x[2,3,6,7] -> row r1 — the m16n16 f32 accumulator layout).
#pragma unroll
        for (int ob = 0; ob < NOB; ob++) {
            acc[ob].x[0] *= aa0; acc[ob].x[1] *= aa0;
            acc[ob].x[2] *= aa1; acc[ob].x[3] *= aa1;
            acc[ob].x[4] *= aa0; acc[ob].x[5] *= aa0;
            acc[ob].x[6] *= aa1; acc[ob].x[7] *= aa1;
        }

        // Build the P@V A-operand (f16 matrix_a) from the scaled fragments IN
        // PLACE. matrix_a m16n16k16 row_major and the f32 accumulator use the
        // SAME (row,col) layout, so pa.x[i] == fc[cc].x[i] element-wise. Ks in
        // QK^T is col_major; V in P@V is row_major (both validated standalone).
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa[FA_TKV / 16];
#pragma unroll
        for (int cc = 0; cc < FA_TKV / 16; cc++) {
            int quad = cc * 4;
            pa[cc].x[0] = __float2half(p0[quad + 0]);
            pa[cc].x[1] = __float2half(p0[quad + 1]);
            pa[cc].x[2] = __float2half(p1[quad + 0]);
            pa[cc].x[3] = __float2half(p1[quad + 1]);
            pa[cc].x[4] = __float2half(p0[quad + 2]);
            pa[cc].x[5] = __float2half(p0[quad + 3]);
            pa[cc].x[6] = __float2half(p1[quad + 2]);
            pa[cc].x[7] = __float2half(p1[quad + 3]);
        }
        // acc = acc*alpha + P · V. V (B) is row_major from Vs.
#pragma unroll
        for (int kk0 = 0; kk0 < FA_TKV; kk0 += 16) {
#pragma unroll
            for (int ob = 0; ob < NOB; ob++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, &Vs[kk0 * sstr + ob * 16], sstr);
                wmma::mma_sync(acc[ob], pa[kk0 / 16], vb, acc[ob]);
            }
        }
        // #865: only the triple scheme prefetches here (two tiles ahead, into the
        // buffer the previous iteration read — safe without a trailing barrier,
        // because every warp left that read before the barrier at the top of this
        // iteration). The other two stage at the top and keep the trailing barrier.
        if (NBUF == 3) {
            const int nxt2 = kt + PREF * FA_TKV;
            __half* Kn = Kb + ((bidx + PREF) % NBUF) * FA_TKV * sstr;
            __half* Vn = Vb + ((bidx + PREF) % NBUF) * FA_TKV * sstr;
#if __CUDA_ARCH__ >= 800
            if (nxt2 < kv_end) {
                fa_stage_kv_async<MAP, LAYOUT>(k, v, Kn, Vn, bound, mt, nxt2, kv_end, hk, hd,
                                               stride_kv, sstr, tid, FA_NT, row_bytes);
                asm volatile("cp.async.commit_group;\n");
            }
#else
            // pre-sm80: the same synchronous copy, one tile earlier — no overlap,
            // but the identical instruction mix and a correct result.
            if (nxt2 < kv_end) {
                fa_stage_kv_async<MAP, LAYOUT>(k, v, Kn, Vn, bound, mt, nxt2, kv_end, hk, hd,
                                               stride_kv, sstr, tid, FA_NT, row_bytes);
            }
#endif
        } else {
            // The hd-64 rotation and the single-buffer packed arm both stage into a
            // tile at the top of the next iteration, so they keep the trailing
            // barrier; the triple rotation above is what makes it unnecessary.
            __syncthreads();
        }
        bidx = (bidx + 1) % NBUF;
    }

    if constexpr (Q8OUT) {
        // #1005: the output quantizer reuses the K/V area, so every warp must
        // have left its last read before the stage is overwritten.
        __syncthreads();
    }

    // write out: acc / l — rows with l == 0 stay 0 (fully masked). Full tiles
    // store the fragments straight to global o; the tail tile writes per element
    // with a row predicate (record 119 — it used to stage through shared memory).
    // SKIP_F32 (#1006) compiles out both global-o paths; the Q8OUT stage below
    // still receives every value it needs.
    if (tile_full) {
        float i0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        float i1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
#pragma unroll
        for (int ob = 0; ob < NOB; ob++) {
            acc[ob].x[0] *= i0; acc[ob].x[1] *= i0;
            acc[ob].x[2] *= i1; acc[ob].x[3] *= i1;
            acc[ob].x[4] *= i0; acc[ob].x[5] *= i0;
            acc[ob].x[6] *= i1; acc[ob].x[7] *= i1;
            if constexpr (!SKIP_F32) {
                wmma::store_matrix_sync(
                    &o[(size_t)(tq0 + wm * 16) * ne_q + h * hd + ob * 16],
                    acc[ob], ne_q, wmma::mem_row_major);
            }
            if constexpr (Q8OUT) {
                wmma::store_matrix_sync(
                    &reinterpret_cast<float*>(smem)[(size_t)(wm * 16) * OSTR + ob * 16],
                    acc[ob], OSTR, wmma::mem_row_major);
            }
        }
    } else {
        // #865: the tail tile stores per element with a row predicate.
        //
        // The pre-#865 path staged the FA_TQ x hd f32 output tile through the
        // shared-memory region the KV loop had freed; at FA_TQ = 128 that is 64 KB
        // at hd 128, more than the block's whole budget, and the predicate is exact
        // anyway. Each lane owns two fragment rows (r0 = lane>>2, r1 = r0 + 8) and
        // the column pair `2 * (lane&3)` plus its +8 partner in every 16-column
        // block — the same mapping the softmax and the rescale already use.
        float i0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        float i1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
        const int r0 = lane >> 2, r1 = r0 + 8;
        const int t0r = tq0 + wm * 16 + r0, t1r = tq0 + wm * 16 + r1;
        const int c0 = 2 * (lane & 3);
        float* orow0 = o + (size_t)t0r * ne_q + h * hd;
        float* orow1 = o + (size_t)t1r * ne_q + h * hd;
#pragma unroll
        for (int ob = 0; ob < NOB; ob++) {
            const int base = ob * 16 + c0;
            if (t0r < nt) {
                if constexpr (!SKIP_F32) {
                    orow0[base] = acc[ob].x[0] * i0;
                    orow0[base + 1] = acc[ob].x[1] * i0;
                    orow0[base + 8] = acc[ob].x[4] * i0;
                    orow0[base + 9] = acc[ob].x[5] * i0;
                }
                if constexpr (Q8OUT) {
                    float* sg = reinterpret_cast<float*>(smem) + (size_t)row0 * OSTR + base;
                    sg[0] = acc[ob].x[0] * i0;
                    sg[1] = acc[ob].x[1] * i0;
                    sg[8] = acc[ob].x[4] * i0;
                    sg[9] = acc[ob].x[5] * i0;
                }
            }
            if (t1r < nt) {
                if constexpr (!SKIP_F32) {
                    orow1[base] = acc[ob].x[2] * i1;
                    orow1[base + 1] = acc[ob].x[3] * i1;
                    orow1[base + 8] = acc[ob].x[6] * i1;
                    orow1[base + 9] = acc[ob].x[7] * i1;
                }
                if constexpr (Q8OUT) {
                    float* sg = reinterpret_cast<float*>(smem) + (size_t)row1 * OSTR + base;
                    sg[0] = acc[ob].x[2] * i1;
                    sg[1] = acc[ob].x[3] * i1;
                    sg[8] = acc[ob].x[6] * i1;
                    sg[9] = acc[ob].x[7] * i1;
                }
            }
        }
    }

    if constexpr (Q8OUT) {
        // #1005: emit the record-174 qa8/sda image from the staged f32
        // output, with the standalone prepass's exact arithmetic and addresses.
        // Every block covers one head's HD/32 chunks for its 128-token tile;
        // rows past nt are zero-filled like the standalone prepass.
        __syncthreads();
        const float* stage = reinterpret_cast<const float*>(smem);
        constexpr int CH = HD / 32;
        if constexpr (PAD40OUT) {
            // #1081: the K-quant/legacy counterpart of the #1005 q8 epilogue.
            // Every block covers one head's CH chunks for its 128-token tile;
            // the pad40_t plane is indexed in 64-token blocks ([ntb][nchunk_pad]
            // [2048] qs + [256] packed d|ssum), so a tile spans two blocks and
            // each block writes its head's chunk range into both. Rows past nt
            // are zero-filled; rows past the last whole 64-token block are left
            // alone (the standalone prepass never allocates them either). The
            // whole-256 instantiations (PAD40TAIL=false) keep this #1081 shape
            // exactly: nchunk_pad == nchunk and no tail chunks exist.
            const int nchunk = nh * HD / 32;
            const int nchunk_pad = (nchunk + 7) & ~7;
            const int t_limit = ((nt + 63) >> 6) << 6;
            uint8_t* ysda = reinterpret_cast<uint8_t*>(ys);
            for (int task = tid; task < FA_TQ * CH; task += FA_NT) {
                const int rr = task / CH;
                const int cl = task % CH;
                const int t = tq0 + rr;
                if (t >= t_limit) continue;
                const int r = t & 63;
                const int tb = t >> 6;
                const int b = h * CH + cl;
                uint32_t packed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float dsc = 0.0f;
                int ssum = 0;
                if (t < nt) {
                    const float* src = stage + (size_t)rr * OSTR + cl * 32;
                    float4 sv[8];
                    float am = 0.0f;
#pragma unroll
                    for (int v = 0; v < 8; v++) {
                        sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
                        am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                                             fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
                    }
                    dsc = am / 127.0f;
                    const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
#pragma unroll
                    for (int v = 0; v < 8; v++) {
                        const float* e = &sv[v].x;
                        uint32_t w = 0;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            int q = int(rintf(e[j] * di));
                            q = max(-128, min(127, q));
                            w |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
                            ssum += q;
                        }
                        packed[v] = w;
                    }
                }
                const int t4 = r & 3, grp = r & ~3;
                const int xswz = (r >> 2) & 7;
                const size_t qbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_QASZ
                                   + (size_t)grp * 32;
#pragma unroll
                for (int u = 0; u < 8; u++) {
                    const int off = (((t4 * 2 + (u >> 2)) ^ xswz) << 4) + (u & 3) * 4;
                    *reinterpret_cast<uint32_t*>(yq + qbase + off) = packed[u];
                }
                const int g = r >> 4, t15 = r & 15, qq = t15 & 7, h15 = t15 >> 3;
                const int rg = g >> 1, gsel = g & 1;
                const size_t sbase = ((size_t)tb * nchunk_pad + b) * MMQ_A_SDASZ
                    + ((size_t)rg * 32 + (size_t)qq * 4 + (size_t)gsel * 2 + h15) * 4;
                const __half dh = __float2half(dsc);
                const uint16_t dbits = *reinterpret_cast<const uint16_t*>(&dh);
                *reinterpret_cast<uint32_t*>(ysda + sbase) =
                    (uint32_t)dbits | ((uint32_t)(uint16_t)ssum << 16);
            }
            if constexpr (PAD40TAIL) {
                // #1084: when nchunk_pad > nchunk (e.g. 0.5B 896 = 28 chunks
                // padded to 32), the tail chunks belong to no head and are
                // all-zero in the standalone plane. Each tail chunk is zeroed
                // once, by the head `j % nh`, as contiguous uint4 writes of its
                // per-block qs/sda regions (all-zero is swizzle-invariant).
                // Clipping tb to ntb keeps a partial last tile (nt=20/130) from
                // writing an unallocated block.
                const int ntb = t_limit >> 6;
                const int tail = nchunk_pad - nchunk;
                if (tail > 0 && h < tail) {
                    const int my_tail = (tail - 1 - h) / nh + 1;
                    const int tb0 = tq0 >> 6;
                    const int ntb_tile = min(2, ntb - tb0);
                    for (int tbi = 0; tbi < ntb_tile; ++tbi) {
                        const int tb = tb0 + tbi;
                        for (int ti = 0; ti < my_tail; ++ti) {
                            const int b = nchunk + h + ti * nh;
                            const size_t qoff =
                                ((size_t)tb * nchunk_pad + b) * MMQ_A_QASZ;
                            const size_t soff =
                                ((size_t)tb * nchunk_pad + b) * MMQ_A_SDASZ;
                            for (int w = tid; w < MMQ_A_QASZ / 16; w += FA_NT)
                                *reinterpret_cast<uint4*>(yq + qoff + (size_t)w * 16) =
                                    make_uint4(0, 0, 0, 0);
                            for (int w = tid; w < MMQ_A_SDASZ / 16; w += FA_NT)
                                *reinterpret_cast<uint4*>(ysda + soff + (size_t)w * 16) =
                                    make_uint4(0, 0, 0, 0);
                        }
                    }
                }
            }
        } else {
            const int tb = tq0 >> 7;
            for (int task = tid; task < FA_TQ * CH; task += FA_NT) {
                const int rr = task / CH;
                const int cl = task % CH;
                const int chunk = h * CH + cl;
                const int kt = chunk / kdr;
                const int kd = chunk % kdr;
                uint32_t packed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float dsc = 0.0f;
                if (tq0 + rr < nt) {
                    const float* src = stage + (size_t)rr * OSTR + cl * 32;
                    float4 sv[8];
                    float am = 0.0f;
#pragma unroll
                    for (int v = 0; v < 8; v++) {
                        sv[v] = *reinterpret_cast<const float4*>(src + 4 * v);
                        am = fmaxf(am, fmaxf(fmaxf(fabsf(sv[v].x), fabsf(sv[v].y)),
                                             fmaxf(fabsf(sv[v].z), fabsf(sv[v].w))));
                    }
                    dsc = am / 127.0f;
                    const float di = (dsc != 0.0f) ? 1.0f / dsc : 0.0f;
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
                const size_t qslice = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 32;
                const int sw0 = ((rr & 3) << 1) ^ ((rr >> 2) & 7);
                const int sw1 = (((rr & 3) << 1) + 1) ^ ((rr >> 2) & 7);
                uint8_t* p0 = yq + qslice + (size_t)(kd * 128 + (rr & ~3)) * 32
                            + (size_t)sw0 * 16;
                uint8_t* p1 = yq + qslice + (size_t)(kd * 128 + (rr & ~3)) * 32
                            + (size_t)sw1 * 16;
                *reinterpret_cast<uint4*>(p0) =
                    make_uint4(packed[0], packed[1], packed[2], packed[3]);
                *reinterpret_cast<uint4*>(p1) =
                    make_uint4(packed[4], packed[5], packed[6], packed[7]);
                const size_t sidx = ((size_t)tb * nktile + kt) * (size_t)kdr * 128 * 2
                    + (size_t)(kd * 128 + (rr >> 4) * 8 + (rr & 7)) * 2
                    + (size_t)((rr >> 3) & 1);
                ys[sidx] = __float_as_uint(__half2float(__float2half(dsc)));
            }
        }
    }
}

// ─── #858: stage one layer's packed KV into f16, once ─────────────────────────
// The FA tile staging dequantizes the same packed blocks once per *query tile*
// (ceil(nt / FA_TQ) times per layer at the same cells), which is the +45% of a
// packed hd-128 launch and the +29% of a packed hd-64 one. This pass removes the
// repeat: it walks the causal window's rows once and writes the dequantized
// halves into the caller's scratch, laid out exactly like an f16 KV region (row
// stride nk * hd) so the FA kernel then runs its unchanged `KV_LAYOUT_F16`
// instantiation over it. `kv8_q8_0` is the same converter the tile staging uses,
// so the halves written here are the halves the tile would have produced.
//
// One 8-element group per thread, K and V together. The window is device data
// (`bound[nt - 1] + 1`), so the grid is sized by the arena and blocks past the
// window return without touching memory. Only the causal mode is staged: a
// `kv_map` window resolves its cells through a run list (so the scratch index
// would not be the cell) and a span window's union is not worth a second
// device-side scan here — both keep the per-tile staging.
__global__ void dequant_kv_q8_0_f16(
    const void* __restrict__ k, const void* __restrict__ v,
    __half* __restrict__ sk, __half* __restrict__ sv,
    const int* __restrict__ bound, int nt, int nkt, size_t row_bytes
) {
    const int groups_per_row = nkt / 8;
    const int nrows = bound[nt - 1] + 1;
    const int groups = nrows * groups_per_row;
    const int stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += stride) {
        const int row = g / groups_per_row;
        const int e = (g - row * groups_per_row) * 8;
        kv8_q8_0(sk + (size_t)row * nkt + e, kv_row(k, row, row_bytes), e);
        kv8_q8_0(sv + (size_t)row * nkt + e, kv_row(v, row, row_bytes), e);
    }
}
extern "C" {

int launch_dequant_kv_q8_0_f16(
    const void* k, const void* v, void* sk, void* sv,
    const int* bound, int nt, int nkt, size_t row_bytes, int arena_rows,
    cudaStream_t stream
) {
    // The only upper bound a host has is the arena; the kernel trims to the
    // window itself. Capped so a 32k-cell arena does not ask for a 16k-block
    // grid: the loop is strided, one 8-element group per thread per step.
    long groups = (long)arena_rows * (long)(nkt / 8);
    int blocks = (int)((groups + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    // #162: a documented-fallback launch (the caller keeps the per-tile staging
    // when this fails), so `_opt` and an int return, like `launch_fa_prefill_kv`.
    minfer_launch_prelude("launch:dequant_kv_q8_0_f16", "dequant_kv_q8_0_f16");
    dequant_kv_q8_0_f16<<<blocks, minfer_launch_block("launch:dequant_kv_q8_0_f16", 256), 0, stream>>>(
        k, v, reinterpret_cast<__half*>(sk), reinterpret_cast<__half*>(sv), bound, nt, nkt,
        row_bytes);
    return minfer_launch_ok_opt("launch:dequant_kv_q8_0_f16", "dequant_kv_q8_0_f16") ? 0 : -1;
}

// #865: with the 128-row tile every hd-128 instantiation is above the 48 KiB
// **default** dynamic-smem cap (52,224 B packed, 69,632 B double-buffered f16), so
// the opt-in is back for that head dim (ADR-0034: eager in the pre-warm, lazily
// re-checked here as defence in depth). hd 64 needs none (27,648 / 36,864 B).
static bool fa_optin_hd128(void) {
    const int smem_f16 = (int)(((size_t)FA_TQ + 2 * FA_NBUF_F16_HD128 * FA_TKV) * (128 + 8) * 2);
    const int smem_q8 = (int)(((size_t)FA_TQ + 2 * FA_TKV) * (128 + 8) * 2);
    const int smem_stage = (int)((size_t)FA_TQ * (128 + 4) * 4);
    const int smem_f16_out = smem_f16 > smem_stage ? smem_f16 : smem_stage;
    const int smem_q8_out = smem_q8 > smem_stage ? smem_q8 : smem_stage;
#define FA_OPTIN(C, M, L)                                                                    \
    minfer_smem_optin("attr:fa_prefill_kv", "fa_prefill_kv<" #C "," #M "," #L ",128>",        \
                      (const void*)&fa_prefill_kv<C, M, L, 128>,                             \
                      (L == KV_LAYOUT_F16) ? smem_f16 : smem_q8)
#define FA_OPTIN_Q8(C, M, L)                                                                 \
    minfer_smem_optin("attr:fa_prefill_kv_q8",                                               \
                      "fa_prefill_kv<" #C "," #M "," #L ",128,true>",                        \
                      (const void*)&fa_prefill_kv<C, M, L, 128, true>,                       \
                      (L == KV_LAYOUT_F16) ? smem_f16_out : smem_q8_out)
#define FA_OPTIN_Q8_SKIP(C, M, L)                                                            \
    minfer_smem_optin("attr:fa_prefill_kv_q8_skip",                                          \
                      "fa_prefill_kv<" #C "," #M "," #L ",128,true,true>",                   \
                      (const void*)&fa_prefill_kv<C, M, L, 128, true, true>,                 \
                      (L == KV_LAYOUT_F16) ? smem_f16_out : smem_q8_out)
#define FA_OPTIN_PAD40(C, M, L, SKIP)                                                        \
    minfer_smem_optin("attr:fa_prefill_kv_pad40", "fa_prefill_kv<" #C "," #M "," #L          \
                      ",128,true," #SKIP ",true>",                                           \
                      (const void*)&fa_prefill_kv<C, M, L, 128, true, SKIP, true>,           \
                      (L == KV_LAYOUT_F16) ? smem_f16_out : smem_q8_out)
#define FA_OPTIN_PAD40_TAIL(C, M, L)                                                         \
    minfer_smem_optin("attr:fa_prefill_kv_pad40_tail",                                       \
                      "fa_prefill_kv<" #C "," #M "," #L ",128,true,false,true,true>",        \
                      (const void*)&fa_prefill_kv<C, M, L, 128, true, false, true, true>,    \
                      (L == KV_LAYOUT_F16) ? smem_f16_out : smem_q8_out)
    bool ok = FA_OPTIN(true, false, KV_LAYOUT_F16);
    ok = ok && FA_OPTIN(false, false, KV_LAYOUT_F16);
    ok = ok && FA_OPTIN(false, true, KV_LAYOUT_F16);
    ok = ok && FA_OPTIN(true, false, KV_LAYOUT_Q8_0);
    ok = ok && FA_OPTIN(false, false, KV_LAYOUT_Q8_0);
    ok = ok && FA_OPTIN(false, true, KV_LAYOUT_Q8_0);
    ok = ok && FA_OPTIN_Q8(true, false, KV_LAYOUT_F16);
    ok = ok && FA_OPTIN_Q8(true, false, KV_LAYOUT_Q8_0);
    ok = ok && FA_OPTIN_Q8_SKIP(true, false, KV_LAYOUT_F16);
    ok = ok && FA_OPTIN_Q8_SKIP(true, false, KV_LAYOUT_Q8_0);
    ok = ok && FA_OPTIN_PAD40(true, false, KV_LAYOUT_F16, false);
    ok = ok && FA_OPTIN_PAD40(true, false, KV_LAYOUT_Q8_0, false);
    ok = ok && FA_OPTIN_PAD40(true, false, KV_LAYOUT_F16, true);
    ok = ok && FA_OPTIN_PAD40(true, false, KV_LAYOUT_Q8_0, true);
    ok = ok && FA_OPTIN_PAD40_TAIL(true, false, KV_LAYOUT_F16);
    ok = ok && FA_OPTIN_PAD40_TAIL(true, false, KV_LAYOUT_Q8_0);
#undef FA_OPTIN
#undef FA_OPTIN_Q8
#undef FA_OPTIN_Q8_SKIP
#undef FA_OPTIN_PAD40
#undef FA_OPTIN_PAD40_TAIL
    return ok;
}

int launch_fa_prefill_kv(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode, int nh, int nk, int hd, float scale, int nt,
    int layout, size_t row_bytes,
    cudaStream_t stream
) {
    // Qs + Ks + Vs only (S/P no longer go through shared memory). sstr = hd+8
    // padding; Ks/Vs are FA_TKV rows (the r46 launcher's 3*FA_TQ bug is gone).
    //
    // #845: `hd` selects an instantiation (64 or 128) and is unused otherwise —
    // the tile arithmetic and the smem budget come from the template parameter,
    // so a runtime value could only disagree with them. Both shapes fit under
    // the 48 KiB **default** dynamic-smem cap (18 432 B at hd 64, 34 816 B at
    // hd 128), so this launcher issues no `cudaFuncSetAttribute` opt-in: the
    // pre-#845 block was already a no-op at hd 128, and its "smem exceeds the
    // device limit" fallback could not trigger. A head dim above 128 is not
    // reachable (the backend's guard caps `hd` at 128); if one ever is, it must
    // go back through `minfer_smem_optin` (guard.cu, ADR-0034).
    // #865: the f16 arm double-buffers (see NBUF in the kernel); with the 128-row
    // tile the block count is register-bound, so both shapes afford the pair:
    // 52,224 B at hd 64 and 69,632 B at hd 128, both under the 102,400 B per-SM
    // budget and both **over the 48 KiB default per-block cap** — so the dynamic
    // smem opt-in is required again for every shape (ADR-0034: eager in the
    // pre-warm, lazily re-checked here as defence in depth).
    const size_t nbuf = (layout == KV_LAYOUT_F16)
                            ? (hd == 128 ? FA_NBUF_F16_HD128 : FA_NBUF_F16_HD64)
                            : 1;
    size_t smem = ((size_t)FA_TQ + 2 * nbuf * FA_TKV) * (hd + 8) * 2;
    if (hd == 128) {
        // Cached: the first launch (the capture warmup, #218) makes the driver
        // calls outside any capture window; later launches must not repeat them
        // inside one.
        static bool opted_in = false;
        if (!opted_in) {
            if (!fa_optin_hd128()) return -1;
            opted_in = true;
        }
    }
    dim3 grid((nt + FA_TQ - 1) / FA_TQ, nh, 1);
    // #162: one source site per (hd, layout, window mode) — twelve — so a failed
    // launch names the exact instantiation that failed and the #162 device gate
    // can drive every one of them into a real `cudaErrorInvalidValue`. The
    // non-zero return is the documented fallback contract: the Rust caller then
    // runs the general layout-tagged kernel.
    bool launched = false;
    if (hd == 64) {
        if (layout == KV_LAYOUT_Q8_0) {
            if (mode == ATTN_WIN_MAP) {
                minfer_launch_prelude("launch:fa_prefill_kv__q8_0_map_hd64",
                                      "fa_prefill_kv<false,true,KV_LAYOUT_Q8_0,64>");
                fa_prefill_kv<false, true, KV_LAYOUT_Q8_0, 64><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_map_hd64", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_map_hd64",
                                                "fa_prefill_kv<false,true,KV_LAYOUT_Q8_0,64>");
            } else if (mode == ATTN_WIN_SPAN) {
                minfer_launch_prelude("launch:fa_prefill_kv__q8_0_span_hd64",
                                      "fa_prefill_kv<false,false,KV_LAYOUT_Q8_0,64>");
                fa_prefill_kv<false, false, KV_LAYOUT_Q8_0, 64><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_span_hd64", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_span_hd64",
                                                "fa_prefill_kv<false,false,KV_LAYOUT_Q8_0,64>");
            } else {
                minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_hd64",
                                      "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64>");
                fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_hd64", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_hd64",
                                                "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64>");
            }
        } else if (layout == KV_LAYOUT_F16) {
            if (mode == ATTN_WIN_MAP) {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_map_hd64",
                                      "fa_prefill_kv<false,true,KV_LAYOUT_F16,64>");
                fa_prefill_kv<false, true, KV_LAYOUT_F16, 64><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_map_hd64", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_map_hd64",
                                                "fa_prefill_kv<false,true,KV_LAYOUT_F16,64>");
            } else if (mode == ATTN_WIN_SPAN) {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_span_hd64",
                                      "fa_prefill_kv<false,false,KV_LAYOUT_F16,64>");
                fa_prefill_kv<false, false, KV_LAYOUT_F16, 64><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_span_hd64", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_span_hd64",
                                                "fa_prefill_kv<false,false,KV_LAYOUT_F16,64>");
            } else {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_hd64",
                                      "fa_prefill_kv<true,false,KV_LAYOUT_F16,64>");
                fa_prefill_kv<true, false, KV_LAYOUT_F16, 64><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_causal_hd64", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_hd64",
                                                "fa_prefill_kv<true,false,KV_LAYOUT_F16,64>");
            }
        }
    } else if (hd == 128) {
        // The hd-128 sites keep their pre-#845 names: they are the ones the
        // fixture, the doc anchors and the packed-FA record already refer to.
        if (layout == KV_LAYOUT_Q8_0) {
            if (mode == ATTN_WIN_MAP) {
                minfer_launch_prelude("launch:fa_prefill_kv__q8_0_map",
                                      "fa_prefill_kv<false,true,KV_LAYOUT_Q8_0,128>");
                fa_prefill_kv<false, true, KV_LAYOUT_Q8_0, 128><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_map", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_map",
                                                "fa_prefill_kv<false,true,KV_LAYOUT_Q8_0,128>");
            } else if (mode == ATTN_WIN_SPAN) {
                minfer_launch_prelude("launch:fa_prefill_kv__q8_0_span",
                                      "fa_prefill_kv<false,false,KV_LAYOUT_Q8_0,128>");
                fa_prefill_kv<false, false, KV_LAYOUT_Q8_0, 128><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_span", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_span",
                                                "fa_prefill_kv<false,false,KV_LAYOUT_Q8_0,128>");
            } else {
                minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal",
                                      "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128>");
                fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_causal", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal",
                                                "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128>");
            }
        } else if (layout == KV_LAYOUT_F16) {
            if (mode == ATTN_WIN_MAP) {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_map",
                                      "fa_prefill_kv<false,true,KV_LAYOUT_F16,128>");
                fa_prefill_kv<false, true, KV_LAYOUT_F16, 128><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_map", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_map",
                                                "fa_prefill_kv<false,true,KV_LAYOUT_F16,128>");
            } else if (mode == ATTN_WIN_SPAN) {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_span",
                                      "fa_prefill_kv<false,false,KV_LAYOUT_F16,128>");
                fa_prefill_kv<false, false, KV_LAYOUT_F16, 128><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_span", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_span",
                                                "fa_prefill_kv<false,false,KV_LAYOUT_F16,128>");
            } else {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_causal",
                                      "fa_prefill_kv<true,false,KV_LAYOUT_F16,128>");
                fa_prefill_kv<true, false, KV_LAYOUT_F16, 128><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_causal", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, nullptr, nullptr, 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal",
                                                "fa_prefill_kv<true,false,KV_LAYOUT_F16,128>");
            }
        }
    }
    return launched ? 0 : -1;
}

// #1005: causal f16 / packed-q8_0 FA prefill with the record-174 qa8/sda image
// written from the output tile's freed shared-memory area. The host wrapper
// records the plane in MmqCache for the following q8_0 panel GEMM.
int launch_fa_prefill_kv_q8(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode, int nh, int nk, int hd, float scale, int nt,
    int layout, size_t row_bytes,
    uint8_t* yq, uint32_t* ys, int nktile, int kdr,
    cudaStream_t stream
) {
    if ((hd != 64 && hd != 128) || mode != ATTN_WIN_CAUSAL
        || (layout != KV_LAYOUT_F16 && layout != KV_LAYOUT_Q8_0)) {
        return -1;
    }
    if (yq == nullptr || ys == nullptr || kdr <= 0 || nktile <= 0 || nt <= 0
        || nh <= 0 || nk <= 0 || (long long)nh * hd / 32 != (long long)nktile * kdr) {
        return -1;
    }
    const size_t nbuf = layout == KV_LAYOUT_F16
                            ? (hd == 128 ? FA_NBUF_F16_HD128 : FA_NBUF_F16_HD64)
                            : 1;
    size_t smem = ((size_t)FA_TQ + 2 * nbuf * FA_TKV) * (hd + 8) * 2;
    const size_t stage = (size_t)FA_TQ * (hd + 4) * 4;
    if (stage > smem) smem = stage;
    if (hd == 128) {
        static bool opted_in = false;
        if (!opted_in) {
            if (!fa_optin_hd128()) return -1;
            opted_in = true;
        }
    }
    dim3 grid((nt + FA_TQ - 1) / FA_TQ, nh, 1);
    bool launched = false;
    if (layout == KV_LAYOUT_F16) {
        if (hd == 64) {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_hd64_q8",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_causal_hd64_q8", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_hd64_q8",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true>");
        } else {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_q8",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_causal_q8", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_q8",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true>");
        }
    } else if (hd == 64) {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_hd64_q8",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_hd64_q8", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_hd64_q8",
                                        "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true>");
    } else {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_q8",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_q8", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_q8",
                                        "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true>");
    }
    return launched ? 0 : -1;
}

// #1006: skip-write counterpart of launch_fa_prefill_kv_q8. The causal fused
// kernels still build the qa8/sda plane from the f32 shared stage, but they do
// not write the f32 output `o`; the host records the plane with
// `dead_write = true`. The skip path is only selected after the backend has
// proved the consumer window is direct, contiguous, and panel-ready.
int launch_fa_prefill_kv_q8_skip(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode, int nh, int nk, int hd, float scale, int nt,
    int layout, size_t row_bytes,
    uint8_t* yq, uint32_t* ys, int nktile, int kdr,
    cudaStream_t stream
) {
    if ((hd != 64 && hd != 128) || mode != ATTN_WIN_CAUSAL
        || (layout != KV_LAYOUT_F16 && layout != KV_LAYOUT_Q8_0)) {
        return -1;
    }
    if (yq == nullptr || ys == nullptr || kdr <= 0 || nktile <= 0 || nt <= 0
        || nh <= 0 || nk <= 0 || (long long)nh * hd / 32 != (long long)nktile * kdr) {
        return -1;
    }
    const size_t nbuf = layout == KV_LAYOUT_F16
                            ? (hd == 128 ? FA_NBUF_F16_HD128 : FA_NBUF_F16_HD64)
                            : 1;
    size_t smem = ((size_t)FA_TQ + 2 * nbuf * FA_TKV) * (hd + 8) * 2;
    const size_t stage = (size_t)FA_TQ * (hd + 4) * 4;
    if (stage > smem) smem = stage;
    if (hd == 128) {
        static bool opted_in = false;
        if (!opted_in) {
            if (!fa_optin_hd128()) return -1;
            opted_in = true;
        }
    }
    dim3 grid((nt + FA_TQ - 1) / FA_TQ, nh, 1);
    bool launched = false;
    if (layout == KV_LAYOUT_F16) {
        if (hd == 64) {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_hd64_q8_skip",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_causal_hd64_q8_skip", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_hd64_q8_skip",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,true>");
        } else {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_q8_skip",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__f16_causal_q8_skip", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_q8_skip",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,true>");
        }
    } else if (hd == 64) {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_hd64_q8_skip",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_hd64_q8_skip", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_hd64_q8_skip",
                                        "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,true>");
    } else {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_q8_skip",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, true><<<grid, minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_q8_skip", FA_NT), smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes, yq, ys, nktile, kdr);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_q8_skip",
                                        "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,true>");
    }
    return launched ? 0 : -1;
}

// #1081/#1084: causal f16 / packed-q8_0 FA prefill with the K-quant/legacy
// attention-output pad40_t plane written from the freed output stage. The
// epilogue is the record-174 q8_0 `Q8OUT` machinery with a different store
// layout: one 64-token block of swizzled qs + packed d|ssum per pair of
// 128-token tile halves, matching quantize_q8_0_pad40_t and the raw-NB
// consumer's MmqCache lookup. Mode 1 accepts any whole-32 attention width:
// whole-256 widths launch the #1081 `PAD40TAIL=false` instantiation unchanged,
// while non-256 widths (e.g. 0.5B 896) launch `PAD40TAIL=true`, whose epilogue
// zero-fills the padded tail chunks `[nchunk, nchunk_pad)` so the plane matches
// the standalone prepass byte-for-byte. The skip launcher below keeps its
// whole-256 gate (tail widths never request skip).
int launch_fa_prefill_kv_pad40(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode, int nh, int nk, int hd, float scale, int nt,
    int layout, size_t row_bytes,
    uint8_t* yqs, uint8_t* ysda,
    cudaStream_t stream
) {
    if ((hd != 64 && hd != 128) || mode != ATTN_WIN_CAUSAL
        || (layout != KV_LAYOUT_F16 && layout != KV_LAYOUT_Q8_0)) {
        return -1;
    }
    if (yqs == nullptr || ysda == nullptr || nt <= 0 || nh <= 0 || nk <= 0
        || nh % nk != 0 || (long long)nh * hd % 32 != 0) {
        return -1;
    }
    const size_t nbuf = layout == KV_LAYOUT_F16
                            ? (hd == 128 ? FA_NBUF_F16_HD128 : FA_NBUF_F16_HD64)
                            : 1;
    size_t smem = ((size_t)FA_TQ + 2 * nbuf * FA_TKV) * (hd + 8) * 2;
    const size_t stage = (size_t)FA_TQ * (hd + 4) * 4;
    if (stage > smem) smem = stage;
    if (hd == 128) {
        static bool opted_in = false;
        if (!opted_in) {
            if (!fa_optin_hd128()) return -1;
            opted_in = true;
        }
    }
    dim3 grid((nt + FA_TQ - 1) / FA_TQ, nh, 1);
    bool launched = false;
    const bool tail = (long long)nh * hd % 256 != 0;
    if (tail) {
        // #1084: non-256 attention widths own padded tail chunks; keep their
        // zero-fill in the PAD40TAIL=true instances so the whole-256 kernels
        // keep the #1081 code shape and register count.
        if (layout == KV_LAYOUT_F16) {
            if (hd == 64) {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_hd64_pad40_tail",
                                      "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,false,true,true>");
                fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, false, true, true><<<grid,
                    minfer_launch_block("launch:fa_prefill_kv__f16_causal_hd64_pad40_tail", FA_NT),
                    smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                    yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_hd64_pad40_tail",
                                                "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,false,true,true>");
            } else {
                minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_pad40_tail",
                                      "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,false,true,true>");
                fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, false, true, true><<<grid,
                    minfer_launch_block("launch:fa_prefill_kv__f16_causal_pad40_tail", FA_NT),
                    smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                    yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
                launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_pad40_tail",
                                                "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,false,true,true>");
            }
        } else if (hd == 64) {
            minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_hd64_pad40_tail",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,false,true,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, false, true, true><<<grid,
                minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_hd64_pad40_tail", FA_NT),
                smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_hd64_pad40_tail",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,false,true,true>");
        } else {
            minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_pad40_tail",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,false,true,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, false, true, true><<<grid,
                minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_pad40_tail", FA_NT),
                smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_pad40_tail",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,false,true,true>");
        }
    } else if (layout == KV_LAYOUT_F16) {
        if (hd == 64) {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_hd64_pad40",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,false,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, false, true><<<grid,
                minfer_launch_block("launch:fa_prefill_kv__f16_causal_hd64_pad40", FA_NT),
                smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_hd64_pad40",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,false,true>");
        } else {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_pad40",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,false,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, false, true><<<grid,
                minfer_launch_block("launch:fa_prefill_kv__f16_causal_pad40", FA_NT),
                smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_pad40",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,false,true>");
        }
    } else if (hd == 64) {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_hd64_pad40",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,false,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, false, true><<<grid,
            minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_hd64_pad40", FA_NT),
            smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                            yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_hd64_pad40",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,false,true>");
    } else {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_pad40",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,false,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, false, true><<<grid,
            minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_pad40", FA_NT),
            smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                            yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_pad40",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,false,true>");
    }
    return launched ? 0 : -1;
}

// #1081/#1084: whole-256-only skip-write variant. Tail widths keep the mode-1
// kernel (f32 output written), so they are refused here before any launch.
int launch_fa_prefill_kv_pad40_skip(
    const float* q, const void* k, const void* v, float* o,
    const int* bound, int mode, int nh, int nk, int hd, float scale, int nt,
    int layout, size_t row_bytes,
    uint8_t* yqs, uint8_t* ysda,
    cudaStream_t stream
) {
    if ((hd != 64 && hd != 128) || mode != ATTN_WIN_CAUSAL
        || (layout != KV_LAYOUT_F16 && layout != KV_LAYOUT_Q8_0)) {
        return -1;
    }
    if (yqs == nullptr || ysda == nullptr || nt <= 0 || nh <= 0 || nk <= 0
        || nh % nk != 0 || (long long)nh * hd % 256 != 0) {
        return -1;
    }
    const size_t nbuf = layout == KV_LAYOUT_F16
                            ? (hd == 128 ? FA_NBUF_F16_HD128 : FA_NBUF_F16_HD64)
                            : 1;
    size_t smem = ((size_t)FA_TQ + 2 * nbuf * FA_TKV) * (hd + 8) * 2;
    const size_t stage = (size_t)FA_TQ * (hd + 4) * 4;
    if (stage > smem) smem = stage;
    if (hd == 128) {
        static bool opted_in = false;
        if (!opted_in) {
            if (!fa_optin_hd128()) return -1;
            opted_in = true;
        }
    }
    dim3 grid((nt + FA_TQ - 1) / FA_TQ, nh, 1);
    bool launched = false;
    if (layout == KV_LAYOUT_F16) {
        if (hd == 64) {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_hd64_pad40_skip",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,true,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, true, true><<<grid,
                minfer_launch_block("launch:fa_prefill_kv__f16_causal_hd64_pad40_skip", FA_NT),
                smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_hd64_pad40_skip",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,64,true,true,true>");
        } else {
            minfer_launch_prelude("launch:fa_prefill_kv__f16_causal_pad40_skip",
                                  "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,true,true>");
            fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, true, true><<<grid,
                minfer_launch_block("launch:fa_prefill_kv__f16_causal_pad40_skip", FA_NT),
                smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                                yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
            launched = minfer_launch_ok_opt("launch:fa_prefill_kv__f16_causal_pad40_skip",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_F16,128,true,true,true>");
        }
    } else if (hd == 64) {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_hd64_pad40_skip",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,true,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, true, true><<<grid,
            minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_hd64_pad40_skip", FA_NT),
            smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                            yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_hd64_pad40_skip",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,64,true,true,true>");
    } else {
        minfer_launch_prelude("launch:fa_prefill_kv__q8_0_causal_pad40_skip",
                              "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,true,true>");
        fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, true, true><<<grid,
            minfer_launch_block("launch:fa_prefill_kv__q8_0_causal_pad40_skip", FA_NT),
            smem, stream>>>(q, k, v, o, bound, nh, nk, scale, nt, row_bytes,
                            yqs, reinterpret_cast<uint32_t*>(ysda), 0, 0);
        launched = minfer_launch_ok_opt("launch:fa_prefill_kv__q8_0_causal_pad40_skip",
                                            "fa_prefill_kv<true,false,KV_LAYOUT_Q8_0,128,true,true,true>");
    }
    return launched ? 0 : -1;
}

}

// ─── #223 pre-warm entry for this translation unit ───────────────────────────
// This file owns the template instantiations, so the address-taking must
// happen here (a cross-TU template reference is nvcc #20280-D and can fail
// to link).
extern "C" void minfer_prewarm_attention_prefill_kernels(void) {
    cudaFuncAttributes a;
    // #845: twelve production instantiations — (hd 64, hd 128) x (f16, packed
    // q8_0) x (causal, span, map). The four #1005 fused instantiations are the
    // causal f16 and packed q8_0 variants with Q8OUT; #1006 adds their four
    // skip-f32 siblings. Load-time pre-warm, so the first forward of each shape
    // does not pay the module load (#223).
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 64>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, false, KV_LAYOUT_F16, 64>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, true, KV_LAYOUT_F16, 64>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, false, KV_LAYOUT_Q8_0, 64>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, true, KV_LAYOUT_Q8_0, 64>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 128>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, false, KV_LAYOUT_F16, 128>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, true, KV_LAYOUT_F16, 128>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, false, KV_LAYOUT_Q8_0, 128>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<false, true, KV_LAYOUT_Q8_0, 128>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true>));
    // #1006: the four skip-f32 Q8OUT instantiations.
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, true>));
    // #1081: the eight pad40-output instantiations (mode 1 + skip).
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, false, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, false, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, false, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, false, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, true, true>));
    // #1084: the four mode-1 tail-chunk instantiations (hd 64/128 x f16/q8_0).
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 64, true, false, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_F16, 128, true, false, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 64, true, false, true, true>));
    MINFER_PREWARM_ONE(a, (fa_prefill_kv<true, false, KV_LAYOUT_Q8_0, 128, true, false, true, true>));
    // #858: the once-per-layer packed staging pass.
    MINFER_PREWARM_ONE(a, (dequant_kv_q8_0_f16));
    // #865: every hd-128 instantiation is now above the 48 KiB default dynamic-smem
    // cap; the opt-in belongs here, at load and outside every capture window
    // (ADR-0034). The launcher re-checks lazily and refuses the launch if the
    // device still says no.
    if (!fa_optin_hd128()) {
        fprintf(stderr, "minfer/cuda: fa_prefill_kv hd-128 dynamic-smem opt-in refused at load\n");
    }
}
