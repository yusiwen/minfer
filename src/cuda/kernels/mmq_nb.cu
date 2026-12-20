// src/cuda/kernels/mmq_nb.cu — CUDA kernel source for minfer (issue #263 step 2).
//
// Includes the shared declarations/helpers from `common.cuh`; the
// launchers below live in the translation unit that instantiates the
// kernels they launch (no `-rdc`, no cross-TU template reference).
#include "common.cuh"

template <int KDR>
__global__ void __launch_bounds__(256) mmq_raw_nb_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ q8x,
    float* __restrict__ C, int nt, int od, int id
) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t mmq_nb_sh[];
    // Single-buffer sync-staged, KD=8 totals 43,008 B -> 2 blocks/SM:
    //   qa8     [KDR][64][32]   chunk q8 planes (r22 XOR swizzle, r20 split)
    //   sda_q   [KDR][64]         (d f16 | ssum i16) packed, one uint32 per
    //                             token, Q-MAJOR: within kd the 4 token groups
    //                             for a given lane's pair q are CONTIGUOUS
    //                             (uint32 idx = kd*64 + q*8 + g*2 + half), so a
    //                             lane reads its whole per-chunk d/ssum set with
    //                             TWO LDS.128 (32 LDS.64 -> 16 LDS.128 / k-tile).
    //   qb_raw  [128][128]        raw GGUF qs plane (2 nibbles/byte, full
    //                             super-block per od-row)
    //   sds     [KDR][128] float2 (d | dmin*m): r15 rank-1 rescale terms
    uint8_t* qa8 = mmq_nb_sh;
    uint32_t* sda_q = reinterpret_cast<uint32_t*>(qa8 + KDR * MMQ_NBI * 32);
    uint8_t* qb_raw = reinterpret_cast<uint8_t*>(sda_q + KDR * MMQ_NBI);
    float2* sds = reinterpret_cast<float2*>(qb_raw + MMQ_NBJ * 128);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Each warp owns a private 16-od-row slice and reads the FULL 64-token
    // tile (B fragments warp-exclusive, A fragments warp-shared).
    const int i0 = blockIdx.x * MMQ_NBI;
    const int j0 = blockIdx.y * MMQ_NBJ;
    const int j0w = warp * 16;
    const int nb32 = id >> 5;
    const int nchunk = nb32;
    const int nsb = nb32 >> 3;
    const int nktile = (nchunk + KDR - 1) / KDR;

    float sum[32] = {0.0f};   // [g=4][nh=2][l=4] C accumulators (fp32)

#define RAW_STAGE_NB(kt)                                                      \
    do {                                                                       \
        /* ---- A: r20 split-phase (LDG batch then STS) + r22 XOR swizzle ----*/\
        {                                                                      \
            unsigned av[KDR * 2];   /* 8 words x 64 tok x KDR / 256 thr */     \
            unsigned short dv[2];   /* KDR * NBI/256 = 2 f16 d words */        \
            unsigned sv[2];                                                     \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < KDR * 2; ++i) {                                \
                const int x = threadIdx.x + i * 256;                           \
                const int u = x & 7, r = (x >> 3) & (MMQ_NBI - 1),             \
                          kd = x / (8 * MMQ_NBI);   /* KDR=8, 8*NBI = 512 */  \
                const int tok = i0 + r, c = (kt) * KDR + kd;                   \
                unsigned v = 0;                                                \
                if (tok < nt && c < nchunk)                                    \
                    v = *(const unsigned*)(q8x                                 \
                        + ((size_t)tok * nb32 + c) * 40 + 4 + u * 4);          \
                av[i] = v;                                                     \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 2; ++i) {                                      \
                const int x = threadIdx.x + i * 256;                           \
                const int r = x & (MMQ_NBI - 1), kd = x / MMQ_NBI;  /* x/NBI */ \
                const int tok = i0 + r, c = (kt) * KDR + kd;                   \
                unsigned short d16 = 0; unsigned ss = 0;                       \
                if (tok < nt && c < nchunk) {                                  \
                    const uint8_t* src = q8x + ((size_t)tok * nb32 + c) * 40;  \
                    d16 = *(const unsigned short*)src;                         \
                    ss = (unsigned)(short)*(const int*)(src + 36);             \
                }                                                              \
                dv[i] = d16; sv[i] = ss;                                       \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < KDR * 2; ++i) {                                \
                const int x = threadIdx.x + i * 256;                           \
                const int u = x & 7, r = (x >> 3) & (MMQ_NBI - 1),             \
                          kd = x / (8 * MMQ_NBI);                               \
                const int R = kd * MMQ_NBI + r;                                \
                *(unsigned*)(qa8 + (size_t)(R & ~3) * 32                       \
                    + (size_t)(((((R & 3) << 1) + (u >> 2))                    \
                                ^ ((R >> 2) & 7)) << 4)                        \
                    + (size_t)(u & 3) * 4) = av[i];                            \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 2; ++i) {                                      \
                const int x = threadIdx.x + i * 256;                           \
                const int r = x & (MMQ_NBI - 1), kd = x / MMQ_NBI;             \
                const int g = r >> 4, t = r & 15, q = t & 7, half = t >> 3;    \
                const int rg = g >> 1, gsel = g & 1;                           \
                /* conflict-free: region=g/2 block, q*16B stride, gsel*8B */  \
                *(unsigned*)(sda_q + (size_t)kd * MMQ_NBI                       \
                              + rg * 32 + q * 4 + gsel * 2 + half) =           \
                    dv[i] | (sv[i] << 16);                                     \
            }                                                                  \
        }                                                                      \
        /* ---- B: bulk raw qs super-block copy (r18-style, no staging ALU) */ \
        {                                                                      \
            const int sb = ((kt) * KDR) >> 3;                                  \
            for (int off = threadIdx.x; off < MMQ_NBJ * 8; off += blockDim.x) {\
                const int jj = off >> 3, c8 = off & 7;                         \
                const int j = j0 + jj;                                         \
                uint4 v = make_uint4(0, 0, 0, 0);                              \
                if (j < od && sb < nsb)                                        \
                    v = *(const uint4*)(W + (size_t)j * ((size_t)nsb * 144)    \
                        + (size_t)sb * 144 + 16 + (size_t)c8 * 16);            \
                /* doc 99 P1 XOR swizzle (the A-plane r22 trick applied to  */\
                /* B): rows are 128 B = the full 32-bank span, so unswizzled*/\
                /* rows alias the same banks and the compute's 8-row reads  */\
                /* 4-way-conflict (ncu: 40% excessive shared wavefronts).   */\
                /* Scramble the 16-B chunk index by the row; the compute    */\
                /* read applies the same XOR, so the bytes are unchanged.   */\
                *(uint4*)(qb_raw + (size_t)jj * 128                            \
                          + (size_t)(c8 ^ (jj & 7)) * 16) = v;                 \
            }                                                                  \
        }                                                                      \
        /* ---- B: SDS per-(chunk, od-row) rank-1 rescale terms ---- */        \
        for (int x = threadIdx.x; x < MMQ_NBJ * KDR; x += blockDim.x) {        \
            const int r = x % MMQ_NBJ, kd = x / MMQ_NBJ;                       \
            const int j = j0 + r, c = (kt) * KDR + kd;                         \
            float dv = 0.0f, mv = 0.0f;                                        \
            if (j < od && c < nchunk) {                                        \
                const uint8_t* blk = W + (size_t)j * ((size_t)nsb * 144)       \
                    + (size_t)(c >> 3) * 144;                                  \
                const float d = h2f(*(const uint16_t*)blk);                    \
                const float dmin = h2f(*(const uint16_t*)(blk + 2));           \
                uint8_t sc, m;                                                 \
                get_scale_min_k4(c & 7, blk + 4, &sc, &m);                     \
                dv = d * (float)sc;                                            \
                mv = -(dmin * (float)m);                                       \
            }                                                                  \
            sds[(size_t)kd * MMQ_NBJ + r] = make_float2(dv, mv);               \
        }                                                                      \
    } while (0)

    // r22: precomputed swizzled A-frag byte offsets (identical to wide kernel).
    const unsigned l12m = (unsigned)(lane & 12) * 32;
    const unsigned grc = (unsigned)(((lane & 3) << 1) + ((lane >> 4) & 1)
                             ^ ((lane >> 2) & 3)) << 4;
    unsigned G[4];   // only 4 token groups at T=64
    #pragma unroll
    for (int g = 0; g < 4; g++)
        G[g] = (unsigned)g * 512 + l12m + ((g & 1) ? (grc ^ 64u) : grc);

    RAW_STAGE_NB(0);

    for (int kt = 0; kt < nktile; ++kt) {
        if (kt > 0) RAW_STAGE_NB(kt);
        __syncthreads();

        #pragma unroll
        for (int kd = 0; kd < KDR; kd++) {
            const int c = kt * KDR + kd;
            if (c >= nchunk) break;
            const int sg = c & 7;
            const uint8_t* qat = qa8 + (size_t)kd * MMQ_NBI * 32;

            // A fragments: 4 independent 16-token groups (T=64), r22 G[].
            int a[4][4], b[2][2];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const uint8_t* p = qat + G[g];
                unsigned r0_, r1_, r2_, r3_;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                    "{%0,%1,%2,%3}, [%4];\n"
                    : "=r"(r0_), "=r"(r1_), "=r"(r2_), "=r"(r3_)
                    : "r"((unsigned)__cvta_generic_to_shared(p)));
                a[g][0] = (int)r0_; a[g][1] = (int)r1_;
                a[g][2] = (int)r2_; a[g][3] = (int)r3_;
            }
            // B fragments: raw-nibble in-loop unpack (validated == wide kernel
            // ldmatrix). reg0 = qs[(sg>>1)*32 + (l&3)*4 + 0..3],
            //            reg1 = qs[(sg>>1)*32 + 16 + (l&3)*4 + 0..3].
            {
                const int p = sg >> 1, is_hi = sg & 1, lm3 = lane & 3;
                const unsigned M = 0x0F0F0F0Fu;
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    const int jj = j0w + nh * 8 + (lane >> 2);
                    // doc 99 P1: mirror the staging XOR. Logical 16-B chunks
                    // p*2 and p*2+1 of row jj map to ((p*2) ^ ph) and
                    // ((p*2+1) ^ ph) — XOR each chunk index separately (it
                    // does NOT distribute over the +1).
                    const int ph = jj & 7;
                    const uint8_t* qs0 =
                        qb_raw + (size_t)jj * 128
                        + (size_t)((p * 2) ^ ph) * 16;
                    const uint8_t* qs1 =
                        qb_raw + (size_t)jj * 128
                        + (size_t)((p * 2 + 1) ^ ph) * 16;
                    const uint32_t* q0 = (const uint32_t*)(qs0 + lm3 * 4);
                    const uint32_t* q1 = (const uint32_t*)(qs1 + lm3 * 4);
                    uint32_t v0 = *q0, v1 = *q1;
                    b[nh][0] = (int)(is_hi ? ((v0 >> 4) & M) : (v0 & M));
                    b[nh][1] = (int)(is_hi ? ((v1 >> 4) & M) : (v1 & M));
                }
            }
            int clow[4][2][4];
            #pragma unroll
            for (int g = 0; g < 4; g++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int l = 0; l < 4; l++) clow[g][nh][l] = 0;
            // 8 independent mma chains per thread per chunk (4 A-frags x 2
            // B-frags), all C fragments live simultaneously.
            #pragma unroll
            for (int g = 0; g < 4; g++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    mmq_mma_k32(clow[g][nh], a[g], b[nh]);

            // rescale: exact r15 two-term rank-1 fold (d*sc, -dmin*m).
            float dsv[2][2], dmv[2][2];
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                const float4 sc4 = *(const float4*)(sds
                    + (size_t)kd * MMQ_NBJ + j0w + nh * 8 + (lane & 3) * 2);
                dsv[nh][0] = sc4.x; dsv[nh][1] = sc4.z;
                dmv[nh][0] = sc4.y; dmv[nh][1] = sc4.w;
            }
            // r31: Q-major sda repack — one uint32 per token; the group-region
            // split (g/2 region block, q*16B stride) makes each warp LDS.128
            // read 8 unique 16B words at 16B stride = bank-conflict-free.
            // s0 = groups 0,1, s1 = groups 2,3 (TWO LDS.128 instead of the old
            // four LDS.64). Same values, same per-chunk application points.
            const uint32_t* sda_blk = sda_q + (size_t)kd * MMQ_NBI
                                      + (size_t)(lane >> 2) * 4;
            const uint4 s0 = *(const uint4*)(sda_blk);
            const uint4 s1 = *(const uint4*)(sda_blk + 32);
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                float da_q[2];
                int sa_q[2];
                const unsigned w0 = g == 0 ? s0.x : (g == 1 ? s0.z : (g == 2 ? s1.x : s1.z));
                const unsigned w1 = g == 0 ? s0.y : (g == 1 ? s0.w : (g == 2 ? s1.y : s1.w));
                da_q[0] = h2f((unsigned short)(w0 & 0xFFFF));
                sa_q[0] = (int)(short)(w0 >> 16);
                da_q[1] = h2f((unsigned short)(w1 & 0xFFFF));
                sa_q[1] = (int)(short)(w1 >> 16);
                const float dma[2] = { da_q[0] * (float)sa_q[0],
                                       da_q[1] * (float)sa_q[1] };
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const float da = da_q[l >> 1];
                        const int idx = (g * 2 + nh) * 4 + l;
                        sum[idx] += da * dsv[nh][l & 1] * (float)clow[g][nh][l];
                        sum[idx] += dma[l >> 1] * dmv[nh][l & 1];
                    }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 4; g++)
        #pragma unroll
        for (int nh = 0; nh < 2; nh++)
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int i = i0 + g * 16 + (l >> 1) * 8 + (lane >> 2);
                const int j = j0 + j0w + nh * 8 + (lane & 3) * 2 + (l & 1);
                if (i < nt && j < od)
                    C[(size_t)i * od + j] = sum[(g * 2 + nh) * 4 + l];
            }
#endif // __CUDA_ARCH__ >= 800
}

// --- P6 r34: NB kernel with the A-side layout transform relocated into a
// quantize-transpose prepass (MINFER_MMQ_A_TRANSPOSE=1). Byte-identical
// compute to mmq_raw_nb_kernel (same qa8/sda_q smem content, same ldmatrix
// fragment reads, same rescale) — only the A STAGING differs: the qs plane and
// the packed d|ssum are emitted PRE-TRANSPOSED (quantize_q8_0_pad40_t) so the
// per-(kt, warp) A reads become contiguous bulk LDG->STS with no per-element
// index math (the r22 XOR swizzle and the r31 q-major sda repack are baked into
// the prepass layout). The B (weight) + SDS staging is unchanged.
// r59: DSC=true stages the per-(chunk, od-row) rescale terms
// float2(d*sc, -(dmin*m)) from the registration-time W_dsc f32-pair plane
// (chunk-major, 16-B cp.async stream) instead of decoding them in-staging
// (get_scale_min_k4 + 2 h2f per (chunk, od-row) — the r58 spec's one real
// q4_K staging-ALU residual). DSC=false keeps the scalar decode verbatim.
// #1022 phase 2: LEG = 0 keeps the K-quant block layout; LEG = 1..4 selects
// the 32-value legacy blocks Q4_0 (18 B), Q4_1 (20 B), Q5_0 (22 B), Q5_1
// (24 B). The row's 8-block raw k-tile (144/160/176/192 B) is staged whole
// with coalesced 16-B loads, sds is derived from the staged headers, and
// the B fragment takes the low nibbles as k=0..15 and the high nibbles as
// k=16..31; Q5_x folds its 32-bit qh word into both halves. The sds pair
// carries the rank-1 term for Q4_1/Q5_1 (`+m`); Q4_0/Q5_0 center their
// nibbles in the B fragment (`-8`/`-16`, one `__vsubss4`) like the generic
// arm, so `m` is 0 and the two arms are bit-identical (#1039).
__device__ __forceinline__ uint32_t mmq_legacy_q5_mask(uint32_t qh, int base) {
    uint32_t m = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++)
        m |= ((qh >> (base + j)) & 1u) << (4 + 8 * j);
    return m;
}

// #1065: Q4_0 (LEG == 1) and Q5_0 (LEG == 3) center each B byte like the
// generic arm. The staged bytes only hold the nibble/5-bit value (0..15 or
// 0..31), so ptxas emulates __vsubss4's signed saturating per-byte subtract
// with a long PRMT/LOP3 sequence. On these ranges the exact signed byte is
// `t + (t & xr) * mul`, where `t = v ^ xr` flips the sign bit and the IMAD
// sign-extends it to the upper bits; the fields are disjoint, so the add
// cannot carry across bytes. Byte-identical to the saturating subtract, so
// the raw/generic bitwise parity (#1039) is preserved.
template <int LEG>
__device__ __forceinline__ uint32_t mmq_legacy_center(uint32_t v) {
    static_assert(LEG == 1 || LEG == 3,
                  "mmq_legacy_center is only defined for Q4_0/Q5_0");
    constexpr uint32_t XR = (LEG == 1) ? 0x08080808u : 0x10101010u;
    constexpr uint32_t MUL = (LEG == 1) ? 0x1Eu : 0x0Eu;
    const uint32_t t = v ^ XR;
    return t + (t & XR) * MUL;
}

// #1065: FULL is the whole-tile Q4_0 staging specialization (no runtime
// tail/walign branches); TAIL8 is the #1074 8-mod-16 tail specialization.
// Both are template constants so other instantiations keep their codegen.
template <int KDR, bool DSC, bool Q5K = false, int LEG = 0, bool TAIL8 = false,
          bool FULL = false>
__global__ void __launch_bounds__(256) mmq_raw_nb_bt_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ W_dsc,
    const uint8_t* __restrict__ qa8g,
    const uint8_t* __restrict__ sdag, float* __restrict__ C,
    int nt, int od, int id, int nchunk,
    float* __restrict__ Cpart, int ksplit
) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t mmq_nb_sh[];
    // doc 91: two staging buffer sets — tile kt+1's bulk LDG->STS (and the
    // DSC cp.async sds stream) is prefetched into the other buffer while
    // tile kt computes, hiding the per-tile staging latency that serialised
    // the single-buffer loop (the small-M floor: ntb=1 leaves only od/NBJ
    // blocks, so no other block hides the stall either). Pure data-movement
    // restructure: fragments, operand values and accumulation order are
    // unchanged, so results are bitwise identical to the single-buffer
    // kernel.
    // #1022 phase 1: Q5K=true decodes the 176-byte Q5_K block: the 4-bit qs
    // plane is the same 128 B/row raw layout, qh adds one 32 B/row high-bit
    // plane, and the B-fragment decode ORs the high bit into the int8 q
    // before the same m16n8k32 MMA. Scales/mins stay the 6-bit K-quant
    // encoding read by get_scale_min_k4; no extra resident weight plane.
    constexpr int BBLK = LEG == 1 ? 18 : LEG == 2 ? 20 : LEG == 3 ? 22
                       : LEG == 4 ? 24 : (Q5K ? 176 : 144);
    constexpr int QSOFF = LEG == 1 ? 2 : LEG == 2 ? 4 : LEG == 3 ? 6
                        : LEG == 4 ? 8 : (Q5K ? 48 : 16);
    constexpr int QHOFF = LEG == 3 ? 2 : 4;
    constexpr int RAW_TILE = 8 * BBLK;  // legacy raw k-tile bytes per row
    constexpr size_t QB_SZ = LEG ? (size_t)MMQ_NBJ * RAW_TILE
                                 : (size_t)MMQ_NBJ * 128;
    constexpr int QHB = (!LEG && Q5K) ? MMQ_NBJ * 32 : 0;
    // Q5_1 carries (d, m) f16 pairs exactly; storing the sds pair as the raw
    // 32-bit header halves its staging footprint (4 KiB) so two blocks fit
    // the 100 KiB SM shared memory (occupancy 1 -> 2).
    constexpr size_t SDS_SZ = (LEG == 4) ? (size_t)8 * MMQ_NBJ * 4
                                         : (size_t)8 * MMQ_NBJ * 8;
    constexpr size_t BUF = (size_t)KDR * MMQ_NBI * 32      // qa8
                         + (size_t)KDR * MMQ_NBI * 4       // sda_q
                         + QB_SZ                           // qb_raw (or legacy raw)
                         + (size_t)QHB                     // qh_raw (Q5_K only)
                         + SDS_SZ;                         // sds
    uint8_t* qa8;
    uint32_t* sda_q;
    uint8_t* qb_raw;
    uint8_t* qh_raw;
    float2* sds;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i0 = blockIdx.x * MMQ_NBI;
    const int j0 = blockIdx.y * MMQ_NBJ;
    const int j0w = warp * 16;
    const int nb32 = id >> 5;
    const int nsb = nb32 >> 3;
    const int nktile = (nchunk + KDR - 1) / KDR;
    static_assert(!FULL || LEG == 1, "FULL is only instantiated for Q4_0");
    // #1068: mmq_quantize_transposed pads the A planes to whole 8-chunk
    // k-tiles (zero tail), so legacy raw-NB tails (e.g. id=896) can keep the
    // bulk A staging; for whole-256 shapes nchunk_pad == nchunk.
    const int nchunk_pad = FULL ? nchunk : (nchunk + KDR - 1) / KDR * KDR;
    const size_t wrow = (size_t)(LEG ? nchunk : nsb) * BBLK;
    // #1068: a legacy tail shape's row stride (e.g. 28*18 = 504 B) is not
    // 16-byte aligned, so full-tile uint4 loads would fault; pick the widest
    // natural load width that divides the row stride (16/8/4/2 B). Whole-256
    // shapes keep walign == 16 and the existing fast path.
    const int walign = FULL ? 16
                     : (wrow & 15) == 0 ? 16
                     : (wrow & 7) == 0 ? 8
                     : (wrow & 3) == 0 ? 4 : 2;

    // doc 92: K-split — grid.z slots each own a contiguous tile range and
    // write fp32 partials; ksplit == 1 keeps the single-pass C write. Each
    // slot sums its range in ascending kt order (same per-slot order as the
    // unsplit kernel) and the reduce kernel sums slots in fixed z order,
    // so results are run-to-run bit-stable.
    const int per = ksplit > 1 ? (nktile + ksplit - 1) / ksplit : nktile;
    const int kt_lo = (int)blockIdx.z * per;
    const int kt_hi = min(kt_lo + per, nktile);

    float sum[32] = {0.0f};   // [g=4][nh=2][l=4] C accumulators (fp32)

#define RAW_STAGE_LEGACY(kt)                                                   \
    do {                                                                       \
        const int kt_base = (kt) * KDR;                                        \
        const int kt_tail = min(KDR, nchunk - kt_base);                        \
        if (FULL) {                                                            \
            /* #1065: whole-tile Q4_0 keeps the pre-#1068 fast body (no     */\
            /* runtime tail/walign branches in the 7B Q4_0 path). The tail  */\
            /* kernel is a separate instantiation selected by the launcher. */\
            for (int off = threadIdx.x; off < MMQ_NBJ * (RAW_TILE / 16);       \
                 off += blockDim.x) {                                          \
                const int jj = off / (RAW_TILE / 16);                          \
                const int sl = off % (RAW_TILE / 16);                          \
                const int j = j0 + jj;                                         \
                uint4 v = make_uint4(0, 0, 0, 0);                              \
                if (j < od)                                                    \
                    v = *(const uint4*)(W + (size_t)j * wrow                   \
                        + (size_t)(kt) * RAW_TILE + (size_t)sl * 16);          \
                *(uint4*)(qb_raw + (size_t)jj * RAW_TILE                       \
                          + (size_t)sl * 16) = v;                              \
            }                                                                  \
        } else if (kt_tail == KDR && walign == 16) {                           \
            /* Whole raw k-tile copy: the row's 8 blocks are contiguous and */\
            /* a multiple of 16 B, so the global reads are coalesced (the   */\
            /* earlier per-block u16 staging amplified 7B Q4_0 load sectors */\
            /* ~5x). Full tiles keep this unchanged fast path. */            \
            for (int off = threadIdx.x; off < MMQ_NBJ * (RAW_TILE / 16);       \
                 off += blockDim.x) {                                          \
                const int jj = off / (RAW_TILE / 16);                          \
                const int sl = off % (RAW_TILE / 16);                          \
                const int j = j0 + jj;                                         \
                uint4 v = make_uint4(0, 0, 0, 0);                              \
                if (j < od)                                                    \
                    v = *(const uint4*)(W + (size_t)j * wrow                   \
                        + (size_t)kt_base * BBLK + (size_t)sl * 16);           \
                *(uint4*)(qb_raw + (size_t)jj * RAW_TILE                       \
                          + (size_t)sl * 16) = v;                              \
            }                                                                  \
        } else if (TAIL8 && (LEG == 1 || LEG == 3) && kt_tail == KDR && walign == 8) { \
            /* #1074: a tail row stride such as 28*18 = 504 B is 8- not 16-B */\
            /* aligned, so even and odd rows alternate alignment. The old   */\
            /* walign-8 fallback copied every row as uint2; load 16 B on the */\
            /* aligned rows and fall back to two uint2 only on the odd ones. */\
            /* TAIL8 is a template constant: the full-256 kernel keeps the   */\
            /* exact pre-#1074 body and codegen (no 7B Q4_0 register cost). */\
            /* Only Q4_0/Q5_0 (LEG 1/3) with an 8-mod-16 row stride get the  */\
            /* tail specialization; Q5_1 rows are already 16-B aligned.     */\
            constexpr int NV16 = RAW_TILE / 16;                              \
            for (int off = threadIdx.x; off < MMQ_NBJ * NV16;               \
                 off += blockDim.x) {                                        \
                const int jj = off / NV16;                                  \
                const int sl = off % NV16;                                  \
                const int j = j0 + jj;                                      \
                uint4 v = make_uint4(0, 0, 0, 0);                           \
                if (j < od) {                                               \
                    const uint8_t* src = W + (size_t)j * wrow               \
                        + (size_t)kt_base * BBLK + (size_t)sl * 16;         \
                    if ((((uintptr_t)src) & 15u) == 0) {                    \
                        v = *(const uint4*)src;                             \
                    } else {                                                \
                        const uint2 a = *(const uint2*)src;                 \
                        const uint2 b = *(const uint2*)(src + 8);           \
                        v = make_uint4(a.x, a.y, b.x, b.y);                 \
                    }                                                       \
                }                                                           \
                *(uint4*)(qb_raw + (size_t)jj * RAW_TILE                    \
                          + (size_t)sl * 16) = v;                           \
            }                                                                  \
        } else {                                                               \
            /* #1068: non-256 tail (e.g. id=896 -> 28 blocks: three full  */\
            /* 8-block tiles + one 4-block tail). Copy only the valid      */\
            /* blocks per row at the widest naturally-aligned width; the   */\
            /* partial tile zero-fills the rest. Only tail-shaped rows     */\
            /* take this path (whole-256 shapes stay on the uint4 branch).*/\
            const int row_bytes = kt_tail * BBLK;                              \
            const int nvec = RAW_TILE / walign;                                \
            for (int off = threadIdx.x; off < MMQ_NBJ * nvec;                  \
                 off += blockDim.x) {                                          \
                const int jj = off / nvec;                                     \
                const int sl = off % nvec;                                     \
                const int byte0 = sl * walign;                                 \
                const int j = j0 + jj;                                         \
                const bool live = j < od && byte0 < row_bytes;                 \
                const uint8_t* src = W + (size_t)j * wrow                      \
                    + (size_t)kt_base * BBLK + (size_t)byte0;                  \
                uint8_t* dst = qb_raw + (size_t)jj * RAW_TILE                  \
                    + (size_t)byte0;                                           \
                if (walign == 16) {                                            \
                    uint4 v = make_uint4(0, 0, 0, 0);                          \
                    if (live) v = *(const uint4*)src;                          \
                    *(uint4*)dst = v;                                          \
                } else if (walign == 8) {                                      \
                    uint2 v = make_uint2(0, 0);                                \
                    if (live) v = *(const uint2*)src;                          \
                    *(uint2*)dst = v;                                          \
                } else if (walign == 4) {                                      \
                    uint32_t v = 0;                                            \
                    if (live) v = *(const uint32_t*)src;                       \
                    *(uint32_t*)dst = v;                                       \
                } else {                                                       \
                    uint16_t v = 0;                                            \
                    if (live) v = *(const uint16_t*)src;                       \
                    *(uint16_t*)dst = v;                                       \
                }                                                              \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
        /* sds from the staged raw blocks: d/+m, with the Q4_0/Q5_0 offsets */ \
        for (int off = threadIdx.x; off < MMQ_NBJ * KDR; off += blockDim.x) {  \
            const int r = off & (MMQ_NBJ - 1), kd = off / MMQ_NBJ;             \
            const int j = j0 + r;                                              \
            const bool live = FULL ? (j < od) : (j < od && kd < kt_tail);      \
            if (LEG == 4) {                                                    \
                uint32_t dm = 0;                                               \
                if (live)                                                      \
                    dm = *(const uint32_t*)(qb_raw + (size_t)r * RAW_TILE      \
                        + (size_t)kd * BBLK);                                  \
                reinterpret_cast<uint32_t*>(sds)[(size_t)kd * MMQ_NBJ + r]    \
                    = dm;                                                      \
            } else {                                                           \
                float dv = 0.0f, mv = 0.0f;                                    \
                if (live) {                                                    \
                    const uint8_t* blk = qb_raw + (size_t)r * RAW_TILE        \
                        + (size_t)kd * BBLK;                                   \
                    const float d = h2f(*(const uint16_t*)blk);                \
                    dv = d;                                                    \
                    /* #1039: Q4_0/Q5_0 center nibbles like generic; no rank-1 term. */ \
                     if (LEG == 2)      mv = h2f(*(const uint16_t*)(blk + 2));  \
                    else if (LEG == 4) mv = h2f(*(const uint16_t*)(blk + 2));  \
                }                                                              \
                sds[(size_t)kd * MMQ_NBJ + r] = make_float2(dv, mv);           \
            }                                                                  \
        }                                                                      \
    } while (0)

#define RAW_STAGE_NB_BT(kt)                                                    \
    do {                                                                       \
        /* ---- A: bulk LDG->STS of the pre-transposed qa8/sda (no math) ----*/\
        {                                                                      \
            const size_t qbase = ((size_t)blockIdx.x * nchunk_pad + (size_t)(kt) * KDR) * MMQ_A_QASZ; \
            for (int off = threadIdx.x; off < (KDR * MMQ_NBI * 32) / 16;       \
                 off += blockDim.x)                                            \
                ((uint4*)(qa8))[off] = ((const uint4*)(qa8g + qbase))[off];    \
            const size_t sbase = ((size_t)blockIdx.x * nchunk_pad + (size_t)(kt) * KDR) * MMQ_A_SDASZ; \
            for (int off = threadIdx.x; off < (KDR * MMQ_NBI * 4) / 16;        \
                 off += blockDim.x)                                            \
                ((uint4*)(sda_q))[off] = ((const uint4*)(sdag + sbase))[off];  \
        }                                                                      \
        if (LEG) {                                                             \
            RAW_STAGE_LEGACY(kt);                                              \
        } else {                                                               \
        /* ---- B: bulk raw qs super-block copy (r18-style, no staging ALU) */\
        {                                                                      \
            const int sb = ((kt) * KDR) >> 3;                                  \
            for (int off = threadIdx.x; off < MMQ_NBJ * 8; off += blockDim.x) {\
                const int jj = off >> 3, c8 = off & 7;                         \
                const int j = j0 + jj;                                         \
                uint4 v = make_uint4(0, 0, 0, 0);                              \
                if (j < od && sb < nsb)                                        \
                    v = *(const uint4*)(W + (size_t)j * wrow                   \
                        + (size_t)sb * BBLK + QSOFF + (size_t)c8 * 16);        \
                /* doc 99 P1 XOR swizzle (the A-plane r22 trick applied to  */\
                /* B): rows are 128 B = the full 32-bank span, so unswizzled*/\
                /* rows alias the same banks and the compute's 8-row reads  */\
                /* 4-way-conflict (ncu: 40% excessive shared wavefronts).   */\
                /* Scramble the 16-B chunk index by the row; the compute    */\
                /* read applies the same XOR, so the bytes are unchanged.   */\
                *(uint4*)(qb_raw + (size_t)jj * 128                            \
                          + (size_t)(c8 ^ (jj & 7)) * 16) = v;                 \
            }                                                                  \
            if (Q5K) {                                                         \
                for (int off = threadIdx.x; off < MMQ_NBJ * 2;                 \
                     off += blockDim.x) {                                      \
                    const int jj = off >> 1, c16 = off & 1;                    \
                    const int j = j0 + jj;                                     \
                    uint4 v = make_uint4(0, 0, 0, 0);                          \
                    if (j < od && sb < nsb)                                    \
                        v = *(const uint4*)(W + (size_t)j * wrow             \
                                            + (size_t)sb * BBLK + 16            \
                                            + (size_t)c16 * 16);                \
                    *(uint4*)(qh_raw + (size_t)jj * 32                         \
                              + (size_t)c16 * 16) = v;                         \
                }                                                              \
            }                                                                  \
        }                                                                      \
        /* ---- B: SDS per-(chunk, od-row) rank-1 rescale terms ---- */        \
        /* r59: W_dsc f32 plane (registration-time precompute; chunk-major     \
         * layout plane[c*od + j] = float2(d*sc, -(dmin*m))) removes the       \
         * per-(chunk,row) get_scale_min_k4 branch + 2 h2f converts + 2        \
         * multiplies from the staging critical path (the r56 q6_K mechanism  \
         * applied to the OTHER 63% of bt busy). od even (registration gate)  \
         * => a row PAIR is fully valid or fully beyond od (src-size           \
         * zero-fill); nchunk % 8 == 0 (launch gate) with KDR=8 =>             \
         * c0d+kdd < nchunk always, exactly like the r56 q6_K plane.           \
         * Null plane = DSC=false scalar path, byte-identical. */             \
        if (DSC) {                                                             \
            const int c0d = (kt) * KDR;                                        \
            const int nc2 = MMQ_NBJ / 2;  /* 16-B chunks (2 float2) per kd */  \
            for (int g = threadIdx.x; g < KDR * nc2; g += blockDim.x) {        \
                const int kdd = g / nc2, mm = g % nc2;                         \
                const int j = j0 + 2 * mm;                                     \
                const bool full = (j + 1 < od);                                \
                gemm_cp16(                                                     \
                    (__half*)(void*)(sds + (size_t)kdd * MMQ_NBJ + 2 * mm),    \
                    (const __half*)(const void*)(W_dsc                         \
                        + ((size_t)(c0d + kdd) * (size_t)od + (size_t)j) * 8), \
                    full);                                                     \
            }                                                                  \
            gemm_cp_commit();                                                  \
        } else if (Q5K) {                                                      \
        /* #1022: 256 threads cover 128 rows x 8 chunks; thread t owns row     \
         * r = t & 127 and chunks kd = (t >> 7) + 2i. All of them share the    \
         * same 256-k super-block, so load d/dmin and the 12-byte scale header \
         * once per row instead of once per (chunk, row). */                   \
        const int r = threadIdx.x & (MMQ_NBJ - 1);                             \
        const int kg = threadIdx.x / MMQ_NBJ;                                  \
        const int j = j0 + r;                                                  \
        const int sb = ((kt) * KDR) >> 3;                                      \
        if (j < od && sb < nsb) {                                              \
            const uint8_t* blk = W + (size_t)j * wrow                          \
                + (size_t)sb * BBLK;                                           \
            const float d = h2f(*(const uint16_t*)blk);                        \
            const float dmin = h2f(*(const uint16_t*)(blk + 2));               \
            const uint8_t* scp = blk + 4;                                      \
            for (int kd = kg; kd < KDR; kd += 2) {                             \
                uint8_t sc, m;                                                 \
                get_scale_min_k4(kd, scp, &sc, &m);                            \
                sds[(size_t)kd * MMQ_NBJ + r] =                                \
                    make_float2(d * (float)sc, -(dmin * (float)m));            \
            }                                                                  \
        } else {                                                               \
            for (int kd = kg; kd < KDR; kd += 2)                               \
                sds[(size_t)kd * MMQ_NBJ + r] = make_float2(0.0f, 0.0f);       \
        }                                                                      \
        } else {                                                               \
        for (int x = threadIdx.x; x < MMQ_NBJ * KDR; x += blockDim.x) {        \
            const int r = x % MMQ_NBJ, kd = x / MMQ_NBJ;                       \
            const int j = j0 + r, c = (kt) * KDR + kd;                         \
            float dv = 0.0f, mv = 0.0f;                                        \
            if (j < od && c < nchunk) {                                        \
                const uint8_t* blk = W + (size_t)j * wrow                      \
                    + (size_t)(c >> 3) * BBLK;                                 \
                const float d = h2f(*(const uint16_t*)blk);                    \
                const float dmin = h2f(*(const uint16_t*)(blk + 2));           \
                uint8_t sc, m;                                                 \
                get_scale_min_k4(c & 7, blk + 4, &sc, &m);                     \
                dv = d * (float)sc;                                            \
                mv = -(dmin * (float)m);                                       \
            }                                                                  \
            sds[(size_t)kd * MMQ_NBJ + r] = make_float2(dv, mv);               \
        }                                                                      \
        }                                                                      \
        }                                                                      \
    } while (0)

    const unsigned l12m = (unsigned)(lane & 12) * 32;
    const unsigned grc = (unsigned)(((lane & 3) << 1) + ((lane >> 4) & 1)
                             ^ ((lane >> 2) & 3)) << 4;
    unsigned G[4];
    #pragma unroll
    for (int g = 0; g < 4; g++)
        G[g] = (unsigned)g * 512 + l12m + ((g & 1) ? (grc ^ 64u) : grc);

    // doc 91: double-buffer only when the grid is M-starved (ntb == 1, the
    // small-M regime): there the staging latency of tile kt+1 has no other
    // block to hide behind and pipelining pays. With ntb >= 2 the extra
    // buffer set halves SM residency (84 KB vs 42 KB per block) and cost
    // prefill ~10% (measured), so the single-buffer r59 sequence is kept.
    // doc 92: with a K-split active the grid already has block-level
    // parallelism to spare — keep the single-buffer 42 KB footprint for its
    // higher SM residency (4 vs 2 blocks/SM) and drop the prefetch.
    // #1022 phase 2: legacy stages the whole raw k-tile (up to 24 KiB) and
    // keeps the single-buffer footprint so the 50 KiB maximum fits the SM.
    const bool dbuf = LEG == 0 && nt <= MMQ_NBI && ksplit == 1;

    // prologue: stage the slot's first tile into the buffer the regime owns
    // (double-buffered: the kt_lo parity buffer; single-buffer: buffer 0)
    qa8 = dbuf ? mmq_nb_sh + (size_t)(kt_lo & 1) * BUF : mmq_nb_sh;
    sda_q = reinterpret_cast<uint32_t*>(qa8 + KDR * MMQ_NBI * 32);
    qb_raw = reinterpret_cast<uint8_t*>(sda_q + KDR * MMQ_NBI);
    qh_raw = qb_raw + QB_SZ;
    sds = reinterpret_cast<float2*>(qh_raw + QHB);
    RAW_STAGE_NB_BT(kt_lo);

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        if (dbuf) {
            // prefetch tile kt+1 into the OTHER buffer while tile kt computes
            if (kt + 1 < kt_hi) {
                uint8_t* nb = mmq_nb_sh + (size_t)((kt + 1) & 1) * BUF;
                qa8 = nb;
                sda_q = reinterpret_cast<uint32_t*>(qa8 + KDR * MMQ_NBI * 32);
                qb_raw = reinterpret_cast<uint8_t*>(sda_q + KDR * MMQ_NBI);
                qh_raw = qb_raw + QB_SZ;
                sds = reinterpret_cast<float2*>(qh_raw + QHB);
                RAW_STAGE_NB_BT(kt + 1);
            }
        } else if (kt > kt_lo) {
            // original r59 sequence: restage into the single buffer (the
            // first tile was staged by the prologue)
            RAW_STAGE_NB_BT(kt);
        }
        // r59 visibility rule: tile kt's DSC cp.async group must be complete
        // to THIS thread before the barrier publishes it cross-thread; in the
        // double-buffered regime tile kt+1's group (already issued) may stay
        // in flight (wait_group 1). DSC=false: no groups are issued, no-op.
        qa8 = dbuf ? mmq_nb_sh + (size_t)(kt & 1) * BUF : mmq_nb_sh;
        sda_q = reinterpret_cast<uint32_t*>(qa8 + KDR * MMQ_NBI * 32);
        qb_raw = reinterpret_cast<uint8_t*>(sda_q + KDR * MMQ_NBI);
        qh_raw = qb_raw + QB_SZ;
        sds = reinterpret_cast<float2*>(qh_raw + QHB);
        if (DSC) {
            if (dbuf && kt + 1 < kt_hi) gemm_cp_wait1(); else gemm_cp_wait0();
        }
        __syncthreads();

        #pragma unroll
        for (int kd = 0; kd < KDR; kd++) {
            const int c = kt * KDR + kd;
            if (c >= nchunk) break;
            const int sg = c & 7;
            const uint8_t* qat = qa8 + (size_t)kd * MMQ_NBI * 32;

            int a[4][4], b[2][2];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const uint8_t* p = qat + G[g];
                unsigned r0_, r1_, r2_, r3_;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                    "{%0,%1,%2,%3}, [%4];\n"
                    : "=r"(r0_), "=r"(r1_), "=r"(r2_), "=r"(r3_)
                    : "r"((unsigned)__cvta_generic_to_shared(p)));
                a[g][0] = (int)r0_; a[g][1] = (int)r1_;
                a[g][2] = (int)r2_; a[g][3] = (int)r3_;
            }
            if (LEG) {
                // #1022 phase 2: one 32-value legacy block per chunk. The
                // low nibbles are k=0..15 and the high nibbles k=16..31, so
                // they fill the same v0/v1 B-fragment positions the K-quant
                // arm uses; Q5_x folds the 32-bit qh word into both halves.
                const int lm3 = lane & 3;
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    const int jj = j0w + nh * 8 + (lane >> 2);
                    const uint8_t* blk = qb_raw + (size_t)jj * RAW_TILE
                        + (size_t)sg * BBLK;
                    const uint8_t* qs = blk + QSOFF + lm3 * 4;
                    const uint32_t raw =
                        (uint32_t)*(const uint16_t*)qs
                        | ((uint32_t)*(const uint16_t*)(qs + 2) << 16);
                    uint32_t v0 = raw & 0x0F0F0F0Fu;
                    uint32_t v1 = (raw >> 4) & 0x0F0F0F0Fu;
                    if (LEG >= 3) {
                        const uint8_t* qp = blk + QHOFF;
                        const uint32_t qh =
                            (uint32_t)*(const uint16_t*)qp
                            | ((uint32_t)*(const uint16_t*)(qp + 2) << 16);
                        v0 |= mmq_legacy_q5_mask(qh, lm3 * 4);
                        v1 |= mmq_legacy_q5_mask(qh, 16 + lm3 * 4);
                    }
                    if constexpr (LEG == 1 || LEG == 3) {
                        v0 = mmq_legacy_center<LEG>(v0);
                        v1 = mmq_legacy_center<LEG>(v1);
                    }
                    b[nh][0] = (int)v0;
                    b[nh][1] = (int)v1;
                }
            } else {
            const int p = sg >> 1, is_hi = sg & 1, lm3 = lane & 3;
            const unsigned M = 0x0F0F0F0Fu;
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                const int jj = j0w + nh * 8 + (lane >> 2);
                // doc 99 P1: mirror the staging XOR. Logical 16-B chunks
                // p*2 and p*2+1 of row jj map to ((p*2) ^ ph) and
                // ((p*2+1) ^ ph) — XOR each chunk index separately (it
                // does NOT distribute over the +1).
                const int ph = jj & 7;
                const uint8_t* qs0 =
                    qb_raw + (size_t)jj * 128
                    + (size_t)((p * 2) ^ ph) * 16;
                const uint8_t* qs1 =
                    qb_raw + (size_t)jj * 128
                    + (size_t)((p * 2 + 1) ^ ph) * 16;
                const uint32_t* q0 = (const uint32_t*)(qs0 + lm3 * 4);
                const uint32_t* q1 = (const uint32_t*)(qs1 + lm3 * 4);
                uint32_t v0 = *q0, v1 = *q1;
                uint32_t hm0 = 0, hm1 = 0;
                if (Q5K) {
                    // Q5_K qh byte l carries the high bit for subblock sg
                    // at bit sg; the qs0/qs1 byte positions are the same
                    // l offsets as in the qs plane, so fold the bit into
                    // the per-byte int8 q (0..15 | 16) before the MMA.
                    const uint32_t qh0 = *(const uint32_t*)(qh_raw
                        + (size_t)jj * 32 + (size_t)lm3 * 4);
                    const uint32_t qh1 = *(const uint32_t*)(qh_raw
                        + (size_t)jj * 32 + 16 + (size_t)lm3 * 4);
                    hm0 = ((qh0 >> sg) & 0x01010101u) << 4;
                    hm1 = ((qh1 >> sg) & 0x01010101u) << 4;
                }
                b[nh][0] = (int)((is_hi ? ((v0 >> 4) & M) : (v0 & M)) | hm0);
                b[nh][1] = (int)((is_hi ? ((v1 >> 4) & M) : (v1 & M)) | hm1);
            }
            }
            int clow[4][2][4];
            #pragma unroll
            for (int g = 0; g < 4; g++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int l = 0; l < 4; l++) clow[g][nh][l] = 0;
            #pragma unroll
            for (int g = 0; g < 4; g++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    mmq_mma_k32(clow[g][nh], a[g], b[nh]);

            float dsv[2][2], dmv[2][2];
            if (LEG == 4) {
                // Q5_1 compact sds: each entry is the raw (d, m) f16 pair.
                const uint32_t* sds16 = reinterpret_cast<const uint32_t*>(sds);
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    const uint2 w = *(const uint2*)(sds16
                        + (size_t)kd * MMQ_NBJ + j0w + nh * 8 + (lane & 3) * 2);
                    dsv[nh][0] = h2f((uint16_t)(w.x & 0xFFFFu));
                    dmv[nh][0] = h2f((uint16_t)(w.x >> 16));
                    dsv[nh][1] = h2f((uint16_t)(w.y & 0xFFFFu));
                    dmv[nh][1] = h2f((uint16_t)(w.y >> 16));
                }
            } else {
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    const float4 sc4 = *(const float4*)(sds
                        + (size_t)kd * MMQ_NBJ + j0w + nh * 8 + (lane & 3) * 2);
                    dsv[nh][0] = sc4.x; dsv[nh][1] = sc4.z;
                    dmv[nh][0] = sc4.y; dmv[nh][1] = sc4.w;
                }
            }
            const uint32_t* sda_blk = sda_q + (size_t)kd * MMQ_NBI
                                      + (size_t)(lane >> 2) * 4;
            const uint4 s0 = *(const uint4*)(sda_blk);
            const uint4 s1 = *(const uint4*)(sda_blk + 32);
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                float da_q[2];
                int sa_q[2];
                const unsigned w0 = g == 0 ? s0.x : (g == 1 ? s0.z : (g == 2 ? s1.x : s1.z));
                const unsigned w1 = g == 0 ? s0.y : (g == 1 ? s0.w : (g == 2 ? s1.y : s1.w));
                da_q[0] = h2f((unsigned short)(w0 & 0xFFFF));
                sa_q[0] = (int)(short)(w0 >> 16);
                da_q[1] = h2f((unsigned short)(w1 & 0xFFFF));
                sa_q[1] = (int)(short)(w1 >> 16);
                const float dma[2] = { da_q[0] * (float)sa_q[0],
                                       da_q[1] * (float)sa_q[1] };
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const float da = da_q[l >> 1];
                        const int idx = (g * 2 + nh) * 4 + l;
                        sum[idx] += da * dsv[nh][l & 1] * (float)clow[g][nh][l];
                        if (LEG != 1 && LEG != 3)
                            sum[idx] += dma[l >> 1] * dmv[nh][l & 1];
                    }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 4; g++)
        #pragma unroll
        for (int nh = 0; nh < 2; nh++)
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int i = i0 + g * 16 + (l >> 1) * 8 + (lane >> 2);
                const int j = j0 + j0w + nh * 8 + (lane & 3) * 2 + (l & 1);
                if (i < nt && j < od) {
                    if (ksplit == 1)
                        C[(size_t)i * od + j] = sum[(g * 2 + nh) * 4 + l];
                    else
                        Cpart[((size_t)blockIdx.z * nt + i) * od + j] =
                            sum[(g * 2 + nh) * 4 + l];
                }
            }
#undef RAW_STAGE_NB_BT
#endif // __CUDA_ARCH__ >= 800
}

// r59: w_dsc != 0 selects the DSC=true instantiation (the registration-time
// W_dsc f32-pair plane; the SDS staging is a cp.async stream); w_dsc == 0
// keeps the r34 in-kernel scalar decode. Returns 0 (clean fallback) on any
// cap/mismatch.
// doc 92: deterministic K-split reduce — sums the per-slot fp32 partial
// planes in fixed ascending z order (run-to-run bit-stable, capture-replay
// parity safe; atomicAdd would not be).
__global__ void mmq_ksplit_reduce_kernel(
    const float* __restrict__ parts, float* __restrict__ C,
    int total, int ksplit
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)total) return;
    float acc = parts[idx];
    for (int z = 1; z < ksplit; ++z)
        acc += parts[(size_t)z * (size_t)total + idx];
    C[idx] = acc;
}

extern "C" int launch_mmq_raw_nb_bt_nt(
    int type_id, const uint8_t* w, const uint8_t* w_dsc, const uint8_t* qa8g,
    const uint8_t* sdag, float* c, int nt, int od, int id, int nchunk,
    cudaStream_t stream, int kd, float* cpart, int ksplit
) {
    // #1022 phase 1: type_id 6 selects the Q5_K raw-decode arm; type 5 keeps
    // the original Q4_K arm (and its W_dsc plane). #1022 phase 2: type_id
    // 1..4 select the 32-value legacy arms Q4_0/Q4_1/Q5_0/Q5_1 (LEG 1..4).
    // Other ids never enter here.
    const bool q5k = (type_id == 6);
    const int leg = (type_id >= 1 && type_id <= 4) ? type_id : 0;
    if (kd != 8) return 0;
    if (qa8g == 0 || sdag == 0) return 0;
    // doc 91: the second staging buffer set only for the M-starved regime
    // (ntb == 1, matching the kernel's dbuf flag) — prefill keeps the
    // original 42 KB footprint and its higher SM residency.
    // doc 92: refine the requested ksplit so every z-slot owns a non-empty
    // tile range (an empty slot would leave garbage partials for the reduce)
    int ks = ksplit > 1 ? ksplit : 1;
    {
        const int nktile_all = (nchunk + 7) / 8;
        if (ks > nktile_all) ks = nktile_all;
        if (ks < 1) ks = 1;
        const int per = (nktile_all + ks - 1) / ks;
        ks = (nktile_all + per - 1) / per;
    }
    const bool dbuf_smem =
        leg == 0 && (nt + MMQ_NBI - 1) / MMQ_NBI <= 1 && ks <= 1;
    const int leg_bblk = leg == 1 ? 18 : leg == 2 ? 20 : leg == 3 ? 22
                       : leg == 4 ? 24 : 0;
    // #1074: tail row strides that are 8 but not 16 B aligned use the
    // TAIL8 kernel specialization; Q4_0 whole-tile shapes use the #1065
    // FULL specialization below, and the remaining shapes keep the runtime
    // tail body.
    const bool tail8 = (leg == 1 || leg == 3)
                       && (((size_t)nchunk * (size_t)leg_bblk) & 15u) == 8;
    // #1065: whole-tile Q4_0 shapes get the FULL specialization, whose
    // staging body has no runtime tail/walign branches. Q5_0 keeps the
    // runtime-tail instantiation: FULL measured -1.8% on 0.6B Q5_0
    // (25.7k vs 26.3k), while it fixes 7B Q4_0 (4,001 vs 3,962 SWAR-only).
    // Q5_1 keeps the runtime-tail body too: #1072's FULL LEG4 experiment
    // measured 0.9920x on A2000 Q5_1 and was rejected. Tail shapes keep the
    // TAIL8 / generic tail instantiations below.
    const bool leg_full = leg == 1 && nchunk > 0
                          && (nchunk & 7) == 0;
    const int qb_sz = leg ? MMQ_NBJ * 8 * leg_bblk : MMQ_NBJ * 128;
    const int qh_sz = (!leg && q5k) ? MMQ_NBJ * 32 : 0;
    const int smem = (dbuf_smem ? 2 : 1) * (8 * MMQ_NBI * 32   // qa8
                   + 8 * MMQ_NBI * 4    // sda_q (one uint32 per token)
                   + qb_sz              // qb_raw (or legacy raw k-tile)
                   + qh_sz              // qh_raw (Q5_K only)
                   + (leg == 4 ? 8 * MMQ_NBJ * 4 : 8 * MMQ_NBJ * 8));  // sds
    dim3 grid((nt + MMQ_NBI - 1) / MMQ_NBI, (od + MMQ_NBJ - 1) / MMQ_NBJ, ks);
    // r59: DSC is a template constant, so each instantiation keeps only its
    // own SDS path (the cp.async plane stream vs the scalar decode) — the
    // r53 pattern (no runtime branch in staging).
    const bool dsc = w_dsc != 0;
    // #147: the opt-in's own return value decides; the pre-#147 code read
    // `cudaGetLastError()` here, which treated ANY latch (from anywhere) as
    // "smem/reg cap" and discarded the error code and its origin.
    const char* kname;
    const void* kfn;
    if (leg == 1) {
        if (leg_full) {
            kname = "mmq_raw_nb_bt_kernel<8,false,false,1,false,true>";
            kfn = reinterpret_cast<const void*>(
                &mmq_raw_nb_bt_kernel<8, false, false, 1, false, true>);
        } else if (tail8) {
            kname = "mmq_raw_nb_bt_kernel<8,false,false,1,true>";
            kfn = reinterpret_cast<const void*>(
                &mmq_raw_nb_bt_kernel<8, false, false, 1, true>);
        } else {
            kname = "mmq_raw_nb_bt_kernel<8,false,false,1>";
            kfn = reinterpret_cast<const void*>(
                &mmq_raw_nb_bt_kernel<8, false, false, 1>);
        }
    } else if (leg == 2) {
        kname = "mmq_raw_nb_bt_kernel<8,false,false,2>";
        kfn = reinterpret_cast<const void*>(&mmq_raw_nb_bt_kernel<8, false, false, 2>);
    } else if (leg == 3) {
        if (tail8) {
            kname = "mmq_raw_nb_bt_kernel<8,false,false,3,true>";
            kfn = reinterpret_cast<const void*>(
                &mmq_raw_nb_bt_kernel<8, false, false, 3, true>);
        } else {
            kname = "mmq_raw_nb_bt_kernel<8,false,false,3>";
            kfn = reinterpret_cast<const void*>(
                &mmq_raw_nb_bt_kernel<8, false, false, 3>);
        }
    } else if (leg == 4) {
        kname = "mmq_raw_nb_bt_kernel<8,false,false,4>";
        kfn = reinterpret_cast<const void*>(&mmq_raw_nb_bt_kernel<8, false, false, 4>);
    } else if (q5k) {
        kname = dsc ? "mmq_raw_nb_bt_kernel<8,true,true>"
                    : "mmq_raw_nb_bt_kernel<8,false,true>";
        kfn = dsc ? reinterpret_cast<const void*>(&mmq_raw_nb_bt_kernel<8, true, true>)
                  : reinterpret_cast<const void*>(&mmq_raw_nb_bt_kernel<8, false, true>);
    } else {
        kname = dsc ? "mmq_raw_nb_bt_kernel<8,true>"
                    : "mmq_raw_nb_bt_kernel<8,false>";
        kfn = dsc ? reinterpret_cast<const void*>(&mmq_raw_nb_bt_kernel<8, true>)
                  : reinterpret_cast<const void*>(&mmq_raw_nb_bt_kernel<8, false>);
    }
    if (!minfer_smem_optin("attr:mmq_raw_nb_bt", kname, kfn, smem)) return 0;
    minfer_launch_prelude("launch:mmq_raw_nb_bt", kname);
    if (leg == 1) {
        if (leg_full) {
            mmq_raw_nb_bt_kernel<8, false, false, 1, false, true><<<grid, 256,
                minfer_launch_smem("launch:mmq_raw_nb_bt", smem), stream>>>(
                w, 0, qa8g, sdag, c, nt, od, id, nchunk, cpart, ks);
        } else if (tail8) {
            mmq_raw_nb_bt_kernel<8, false, false, 1, true><<<grid, 256,
                minfer_launch_smem("launch:mmq_raw_nb_bt", smem), stream>>>(
                w, 0, qa8g, sdag, c, nt, od, id, nchunk, cpart, ks);
        } else {
            mmq_raw_nb_bt_kernel<8, false, false, 1><<<grid, 256,
                minfer_launch_smem("launch:mmq_raw_nb_bt", smem), stream>>>(
                w, 0, qa8g, sdag, c, nt, od, id, nchunk, cpart, ks);
        }
    } else if (leg == 2) {
        mmq_raw_nb_bt_kernel<8, false, false, 2><<<grid, 256,
                                                   minfer_launch_smem("launch:mmq_raw_nb_bt", smem),
                                                   stream>>>(w, 0, qa8g, sdag, c, nt, od, id,
                                                             nchunk, cpart, ks);
    } else if (leg == 3) {
        if (tail8) {
            mmq_raw_nb_bt_kernel<8, false, false, 3, true><<<grid, 256,
                minfer_launch_smem("launch:mmq_raw_nb_bt", smem), stream>>>(
                w, 0, qa8g, sdag, c, nt, od, id, nchunk, cpart, ks);
        } else {
            mmq_raw_nb_bt_kernel<8, false, false, 3><<<grid, 256,
                minfer_launch_smem("launch:mmq_raw_nb_bt", smem), stream>>>(
                w, 0, qa8g, sdag, c, nt, od, id, nchunk, cpart, ks);
        }
    } else if (leg == 4) {
        mmq_raw_nb_bt_kernel<8, false, false, 4><<<grid, 256,
                                                   minfer_launch_smem("launch:mmq_raw_nb_bt", smem),
                                                   stream>>>(w, 0, qa8g, sdag, c, nt, od, id,
                                                             nchunk, cpart, ks);
    } else if (q5k && dsc) {
        mmq_raw_nb_bt_kernel<8, true, true><<<grid, 256,
                                              minfer_launch_smem("launch:mmq_raw_nb_bt", smem),
                                              stream>>>(w, w_dsc, qa8g, sdag, c, nt, od, id,
                                                        nchunk, cpart, ks);
    } else if (q5k) {
        mmq_raw_nb_bt_kernel<8, false, true><<<grid, 256,
                                               minfer_launch_smem("launch:mmq_raw_nb_bt", smem),
                                               stream>>>(w, w_dsc, qa8g, sdag, c, nt, od, id,
                                                         nchunk, cpart, ks);
    } else if (dsc) {
        mmq_raw_nb_bt_kernel<8, true><<<grid, 256,
                                        minfer_launch_smem("launch:mmq_raw_nb_bt", smem),
                                        stream>>>(w, w_dsc, qa8g, sdag, c, nt, od, id, nchunk,
                                                  cpart, ks);
    } else {
        mmq_raw_nb_bt_kernel<8, false><<<grid, 256,
                                         minfer_launch_smem("launch:mmq_raw_nb_bt", smem),
                                         stream>>>(w, w_dsc, qa8g, sdag, c, nt, od, id, nchunk,
                                                   cpart, ks);
    }
    if (!minfer_launch_ok_opt("launch:mmq_raw_nb_bt", kname)) return 0;
    if (ks > 1) {
        const int total = nt * od;
        // #162: the reduce is a SEPARATE site token so the gate can arm it
        // alone — arming the kernel's token refuses the launch and returns 0
        // before this line, which would make the reduce site unreachable.
        minfer_launch_prelude("launch:mmq_raw_nb_bt_ksplit", "mmq_ksplit_reduce_kernel");
        mmq_ksplit_reduce_kernel<<<(total + 255) / 256, minfer_launch_block("launch:mmq_raw_nb_bt_ksplit", 256), 0, stream>>>(
            cpart, c, total, ks);
        if (!minfer_launch_ok_opt("launch:mmq_raw_nb_bt_ksplit", "mmq_ksplit_reduce_kernel")) return 0;
    }
    return 1;
}


extern "C" int launch_mmq_raw_nb_nt(
    int type_id, const uint8_t* w, const uint8_t* q8, float* c,
    int nt, int od, int id, cudaStream_t stream, int kd
) {
    (void)type_id;
    // 64-token x 128-od block tile, KD=8 native. Raw qs plane + single-buffer
    // staging = 43,008 B (r31 q-major sda repack shrinks sda_q 4,096 ->
    // 2,048 B) >>> 2 blocks/SM on GB10. KD!=8 is inapplicable to the
    // raw-nibble variant (the qs plane encodes a FULL 256-k super-block), so
    // clean-fallback (return 0) to the wide kernel. smem/reg guards return 0
    // on any cap failure (never silently launch over cap).
    if (kd != 8) return 0;
    const int smem = 8 * MMQ_NBI * 32   // qa8
                   + 8 * MMQ_NBI * 4    // sda_q (one uint32 per token)
                   + MMQ_NBJ * 128      // qb_raw
                   + 8 * MMQ_NBJ * 8;   // sds (float2 = 8B)
    dim3 grid((nt + MMQ_NBI - 1) / MMQ_NBI, (od + MMQ_NBJ - 1) / MMQ_NBJ);
    // #147: the opt-in's own return value decides; the pre-#147 code read
    // `cudaGetLastError()` here, which treated ANY latch (from anywhere) as
    // "smem/reg cap" and discarded the error code and its origin.
    if (!minfer_smem_optin("attr:mmq_raw_nb", "mmq_raw_nb_kernel<8>",
                           reinterpret_cast<const void*>(&mmq_raw_nb_kernel<8>), smem))
        return 0;
    minfer_launch_prelude("launch:mmq_raw_nb", "mmq_raw_nb_kernel<8>");
    mmq_raw_nb_kernel<8><<<grid, 256, minfer_launch_smem("launch:mmq_raw_nb", smem), stream>>>(
        w, q8, c, nt, od, id);
    if (!minfer_launch_ok_opt("launch:mmq_raw_nb", "mmq_raw_nb_kernel<8>")) return 0;
    return 1;
}


// ─── #223 pre-warm entry for this translation unit ───────────────────────────
// This file owns the template instantiations, so the address-taking must
// happen here (a cross-TU template reference is nvcc #20280-D and can fail
// to link).
extern "C" void minfer_prewarm_mmq_nb_kernels(void) {
    cudaFuncAttributes a;
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, true>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, true>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, true, true>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, false, 1>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, false, 1, true>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, false, 2>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, false, 3>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, false, 3, true>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_bt_kernel<8, false, false, 4>));
    MINFER_PREWARM_ONE(a, (mmq_raw_nb_kernel<8>));
}
