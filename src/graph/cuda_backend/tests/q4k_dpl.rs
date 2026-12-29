//! #1151: Q4_K decode dense split-plane (dpl) geometry table and dispatch.
//!
//! The plane is per row `[qs: nbe*128 B][sc: nbe*16 B]` at a 32-byte-aligned
//! row stride; a 64-element pair's 32 qs bytes become one aligned 32-byte load
//! (`LDG.E.ENL2.256` on sm_121) and its 16-byte header one `uint4`. The
//! per-pair math and the accumulation/reduction order are the raw v2 / r8
//! kernels' verbatim, so the decode output is bitwise-identical
//! (`cuda::d38_probe_tests::cuda_q4k_dpl_bitwise`).
//!
//! This module pins the pure geometry table: the plane exists only for
//! `id % 256 == 0` (registration gate), `id <= 1024` (`npair <= 16`) takes the
//! half-warp r8-dpl geometry and larger ids the one-row v2-dpl geometry. The
//! raw r8 gate (`q4k_r8_eligible`) keeps its `od >= 2048` guard; the dpl
//! geometry is chosen by id alone because at `id = 1024` the half-warp dense
//! kernel also wins at `od = 1024` (`k` 67.5 -> 50.4 us in the microbenchmark,
//! record 228).

use super::*;
use crate::cuda::CudaState;

#[test]
fn cuda_q4k_dpl_shape_table() {
    // id <= 1024 (npair <= 16) -> r8-dpl; larger ids -> one-row v2-dpl.
    // Non-256-multiple ids never have a plane (registration gate).
    for (id, want) in [
        (256usize, true),
        (512, true),
        (768, true),
        (1024, true),
        (1280, false),
        (2048, false),
        (3072, false),
        (3584, false),
        (5120, false),
        (13824, false),
        (18944, false),
        (896, false),  // 0.5B Q4_K id 896: not a 256-multiple -> no plane
        (1056, false), // partial tail -> no plane
    ] {
        assert_eq!(
            CudaState::q4k_dpl_uses_r8(id),
            want,
            "q4_K dpl geometry for id {id}"
        );
    }
    // The Qwen3-0.6B Q4_K_M shapes of the #1151 A/B fixture: both dense
    // geometries appear; the raw r8 gate alone would send `k` to the one-row
    // kernel, while the dense geometry runs the half-warp kernel there.
    for (od, id, want_r8) in [
        (1024usize, 1024usize, true), // k
        (1024, 2048, false),          // o
        (1024, 3072, false),          // down
        (2048, 1024, true),           // q
        (4096, 1024, true),           // qkv
        (6144, 1024, true),           // gate+up
    ] {
        assert_eq!(
            CudaState::q4k_r8_eligible(od, id),
            od >= 2048,
            "raw r8 gate od {od} id {id}"
        );
        assert_eq!(
            CudaState::q4k_dpl_uses_r8(id),
            want_r8,
            "dpl geometry od {od} id {id}"
        );
    }
}
