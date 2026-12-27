//! #1108: small/medium-id Q4_K/Q6_K decode shape table.
//!
//! Two levers, both bitwise-equal to the baseline launches:
//!
//! - **Q4_K**: the half-warp row-per-warp kernel (`q4_k_q8_mmvq_r8`, 16 rows
//!   per 256-thread block) when `id <= 1024 && id % 256 == 0 && od >= 2048`.
//!   `npair = id/64 <= 16`, so the active lanes and the 16-lane shuffle order
//!   reproduce the one-row v2 launch's warp reduce (remaining lanes are zeros);
//!   the `od >= 2048` guard keeps the small-`od` shapes (k / o / down at
//!   `od == 1024`) on the one-row kernel, whose 1024 blocks fill the SMs
//!   better than 64 half-warp blocks (record 215 §3).
//! - **Q6_K**: the one-row dense-split-plane kernel launches 64 threads at
//!   `id <= 1024`, 128 at `id <= 3072`, and the existing 256 above. Every
//!   routed shape has `npair <= blockDim`, so the unit-to-lane mapping and the
//!   ascending `warp_sums` order are unchanged.
//!
//! Two layers: the pure shape table pinned at both sides of every edge
//! (including the 0.5B/7B/14B ids that must keep the baseline), and direct
//! kernel parity — the table's geometry vs the baseline launch on the same
//! registered weight and activation row, compared **bitwise**.

use super::mmvq_gate::{gen_q4k, gen_q6k, gen_xs};
use super::*;

#[test]
fn cuda_small_id_mmvq_shape_table() {
    use crate::cuda::CudaState;
    // Q4_K r8: only id <= 1024 (multiple of 256) AND od >= 2048.
    for (od, id, want) in [
        (2048usize, 1024usize, true), // Qwen3 q
        (4096, 1024, true),           // Qwen3 qkv concat (homogeneous layers)
        (6144, 1024, true),           // Qwen3 ffn gate+up concat
        (151936, 1024, true),         // any small-id tied lm_head of this shape
        (1024, 1024, false),          // k: one-row fills the SMs better
        (1024, 2048, false),          // o
        (1024, 3072, false),          // ffn down
        (2048, 2048, false),          // id > Q4K_R8_MAX_ID
        (2048, 3072, false),
        (4096, 3584, false),   // 7B q / qkv (id > 1024)
        (18944, 3584, false),  // 7B gate+up
        (152064, 3584, false), // 7B lm_head
        (3584, 896, false),    // 0.5B: id 896 not a 256-multiple
        (4864, 896, false),
        (1024, 1056, false), // partial tail (v1 kernel)
    ] {
        assert_eq!(
            CudaState::q4k_r8_eligible(od, id),
            want,
            "q4_K r8 eligibility for od={od} id={id}"
        );
    }
    // Q6_K dense split-plane: 64 at id <= 1024, 128 at 1024 < id <= 3072, 256
    // above; the dpl plane exists only for 256-multiple ids.
    for (id, want) in [
        (256usize, 64usize),
        (512, 64),
        (1024, 64),
        (1280, 128),
        (2048, 128),
        (3072, 128),
        (3328, 256),
        (3584, 256),
        (5120, 256),
        (13824, 256),
        (18944, 256),
        (896, 256),
        (1056, 256),
    ] {
        assert_eq!(
            CudaState::q6k_dpl_block_threads(id),
            want,
            "q6_K dpl block for id {id}"
        );
    }
}

#[test]
fn cuda_small_id_mmvq_is_bitwise_equal_to_the_one_row_launch() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    // Issue #188: direct `cb.state.*` kernel calls must land on THIS backend's
    // stream so the following copy_to_host waits on them; serialize against
    // the other MMVQ parity tests (shared scratch).
    let _bound = cb.bind();
    let _guard = crate::cuda::CudaState::model_load_guard();

    // Q4_K: r8 half-warp vs one-row v2 at the eligible (od >= 2048, id 1024)
    // shapes. Wide `od` covers the tail block (rows not a multiple of 16).
    for (k, (od, id)) in [(2048usize, 1024usize), (4096, 1024), (6144, 1024)]
        .into_iter()
        .enumerate()
    {
        let wb = gen_q4k(od, id, 0x1108_0000 + k as u64);
        let name = format!("m1108_q4k_{k}");
        cb.state.register_weight(&name, &wb);
        let xs = gen_xs(id, 0xA110_0000 + k as u64);
        let xb = cb.alloc_buffer(id);
        cb.write_host(xb, &xs).unwrap();
        let wptr = cb.state.get_weight_ptr(&name).unwrap();
        let ob_old = cb.alloc_buffer(od);
        cb.state.q4_k_decode_mmvq(
            wptr,
            cb.ptr_of(xb).unwrap(),
            cb.ptr_of(ob_old).unwrap(),
            od,
            id,
            1,
        );
        let got_old = cb.copy_to_host(ob_old).unwrap();
        let ob_new = cb.alloc_buffer(od);
        cb.state.q4_k_decode_mmvq_r8(
            wptr,
            cb.ptr_of(xb).unwrap(),
            cb.ptr_of(ob_new).unwrap(),
            od,
            id,
            1,
        );
        let got_new = cb.copy_to_host(ob_new).unwrap();
        assert!(
            crate::cuda::CudaState::q4k_r8_eligible(od, id),
            "od={od} id={id} must be in the Q4_K r8 table"
        );
        assert_eq!(
            got_old, got_new,
            "Q4_K od={od} id={id}: the half-warp r8 output differs from the one-row v2 launch"
        );
        println!("[small-id] q4_K od={od} id={id}: r8 bitwise equal to one-row v2");
    }
    // A tail-od shape (od 2050 is not a multiple of 16) exercises the clamped
    // row; only the valid rows may differ from the one-row output (they must
    // not: the clamped tail lane writes nothing).
    {
        let (od, id) = (2050usize, 1024usize);
        let wb = gen_q4k(od, id, 0x1108_00AA);
        let name = "m1108_q4k_tail".to_string();
        cb.state.register_weight(&name, &wb);
        let xs = gen_xs(id, 0xA110_00AA);
        let xb = cb.alloc_buffer(id);
        cb.write_host(xb, &xs).unwrap();
        let wptr = cb.state.get_weight_ptr(&name).unwrap();
        let ob_old = cb.alloc_buffer(od);
        cb.state.q4_k_decode_mmvq(
            wptr,
            cb.ptr_of(xb).unwrap(),
            cb.ptr_of(ob_old).unwrap(),
            od,
            id,
            1,
        );
        let got_old = cb.copy_to_host(ob_old).unwrap();
        let ob_new = cb.alloc_buffer(od);
        cb.state.q4_k_decode_mmvq_r8(
            wptr,
            cb.ptr_of(xb).unwrap(),
            cb.ptr_of(ob_new).unwrap(),
            od,
            id,
            1,
        );
        let got_new = cb.copy_to_host(ob_new).unwrap();
        assert_eq!(got_old, got_new, "Q4_K od={od} id={id}: tail row mismatch");
        println!("[small-id] q4_K od={od} id={id}: tail-clamped r8 bitwise equal");
    }

    // Q6_K: dense split-plane block table vs the 256-thread baseline. id 1024
    // -> 64 threads (Qwen3 attn_v + tied lm_head), id 2048 and 3072 -> 128
    // threads (ffn_down).
    for (k, (od, id)) in [(64usize, 1024usize), (256, 1024), (64, 2048), (64, 3072)]
        .into_iter()
        .enumerate()
    {
        let wb = gen_q6k(od, id, 0x6608_0000 + k as u64);
        let name = format!("m1108_q6k_{k}");
        cb.state.register_weight_q6k_padded(&name, &wb, od, id);
        let xs = gen_xs(id, 0xB110_0000 + k as u64);
        let xb = cb.alloc_buffer(id);
        cb.write_host(xb, &xs).unwrap();
        let wptr = cb.state.get_weight_ptr(&name).unwrap();
        let block = crate::cuda::CudaState::q6k_dpl_block_threads(id);
        assert!(block < 256, "Q6_K id {id} must be in the small-id table");
        let mut outs = Vec::new();
        for b in [256usize, block] {
            let ob = cb.alloc_buffer(od);
            cb.state.q6_k_decode_mmvq(
                wptr,
                cb.ptr_of(xb).unwrap(),
                cb.ptr_of(ob).unwrap(),
                od,
                id,
                1,
                true,
                b,
            );
            outs.push(cb.copy_to_host(ob).unwrap());
        }
        assert_eq!(
            outs[0], outs[1],
            "Q6_K od={od} id={id}: block {block} output differs from the 256-thread launch"
        );
        println!("[small-id] q6_K od={od} id={id} block={block}: bitwise equal to 256");
    }
}
