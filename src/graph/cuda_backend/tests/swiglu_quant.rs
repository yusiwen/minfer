//! #1194: the decode `Op::SwiGLU` producer writes the pad40 q8_0 plane its
//! following unfused-FFN down projection hits.
//!
//! Qwen2.5-7B's `n_ff = 18944` exceeds the `FusedFFN` gate (`nf <= 16384`), so
//! its decode FFN runs separate `ffn_gate` / `ffn_up` matmuls, a standalone
//! two-input `Op::SwiGLU`, then the `ffn_down` matmul. Before #1194 the `SwiGLU`
//! node launched `swiglu_f32` and the down matmul missed the `MmqCache`, paying
//! a standalone `quantize_q8_0_pad40` per layer. The decode (`rows == 1`,
//! `dim % 32 == 0`) unfused path now runs one `swiglu_f32_quant_pad40` launch
//! that writes the f32 output and the pad40 plane, recording the plane against
//! the output pointer; the following `MatMul` is in the preserve set, so its
//! decode MMVQ arm hits the plane.
//!
//! The test builds the two-node synthetic decode graph (`SwiGLU` → Q8_0
//! `MatMul`) and drives `execute_node` directly:
//!
//! 1. unfused arm (`no_decode_a_fuse`): plain `swiglu_f32` + the matmul's
//!    standalone quantize → reference SwiGLU f32 output and down output;
//! 2. fused arm: the fused producer must write the same f32 bits and record
//!    the plane at the SwiGLU output pointer;
//! 3. probe: overwrite the f32 SwiGLU output with garbage and re-run the matmul
//!    — the recorded plane (keyed at the output pointer, not cleared by the
//!    `MatMul`) must produce the bit-identical down output; clearing the cache
//!    first must make the same call re-quantize the garbage and differ.
//!
//! Dropping the decode producer's plane record turns this test red.

use super::*;
use crate::graph::builder::GraphBuilder;
use crate::graph::ops::Op;
use crate::graph::ComputeGraph;
use crate::tensor::{Tensor, TensorType};

/// Deterministic f32 values in [-2, 2).
fn gen(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        v.push(x * 2.0);
    }
    v
}

/// Q8_0 rows for the down-projection weight matrix: f16 scale 0.01..0.02 plus
/// signed payloads, the same synthetic shape the other CUDA backend gates use.
fn q8_0_weight_bytes(od: usize, id: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(od * (id / 32) * 34);
    for r in 0..od {
        for b in 0..(id / 32) {
            let sc = 0.01f32 + 0.002 * ((r + b) % 5) as f32;
            raw.extend_from_slice(&half::f16::from_f32(sc).to_le_bytes());
            for j in 0..32usize {
                let q = ((r * 37 + b * 11 + j * 5) % 251) as i32 - 125;
                raw.push(q as i8 as u8);
            }
        }
    }
    raw
}

fn synthetic_graph(nf: usize, od: usize, weight_name: &str) -> (ComputeGraph, usize, usize) {
    let mut b = GraphBuilder::new();
    let gate = b.input("gate", [nf, 1, 1, 1], DType::F32);
    let up = b.input("up", [nf, 1, 1, 1], DType::F32);
    let sw = b.swiglu(gate, up);
    let mut w = Tensor::new(TensorType::Q8_0, &[nf as i64, od as i64, 1, 1]);
    w.name = weight_name.to_string();
    let down = b.matmul(sw, &w, None);
    b.output(down);
    let g = b.build();
    let sw_id = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::SwiGLU))
        .expect("swiglu node")
        .id;
    let down_id = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::MatMul { .. }))
        .expect("matmul node")
        .id;
    (g, sw_id, down_id)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// #1194: the decode SwiGLU producer writes the pad40 plane at its output
/// pointer, the following MatMul hits it, and the unfused arm is bit-identical.
#[test]
fn decode_swiglu_quant_producer_matches_unfused_and_preserves_plane() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let nf = 512usize;
    let od = 512usize;
    let name = "swigluq_syn_down";
    let st = crate::cuda::CudaState::get().expect("CUDA state");
    st.register_weight(name, &q8_0_weight_bytes(od, nf));

    let (g, sw_id, down_id) = synthetic_graph(nf, od, name);
    let mut cb = pool().expect("CUDA backend");
    let bgate = cb.alloc_buffer(nf);
    let bup = cb.alloc_buffer(nf);
    let bsw = cb.alloc_buffer(nf);
    let bdown = cb.alloc_buffer(od);
    let gate = gen(nf, 0x1194_0001);
    let up = gen(nf, 0x1194_0002);
    cb.write_host(bgate, &gate).unwrap();
    cb.write_host(bup, &up).unwrap();

    let cfg = crate::config::get().clone();
    let mut unfused_cfg = cfg.clone();
    unfused_cfg.no_decode_a_fuse = true;

    // --- arm A: unfused pair (MINFER_NO_DECODE_A_FUSE shape) ---
    crate::config::with_config(unfused_cfg, || {
        cb.exec_ids(&g.nodes[sw_id], &[bgate, bup], bsw, None)
            .expect("unfused SwiGLU executes");
        let base = cb.ptr_of(bsw).expect("swiglu output ptr") as usize;
        assert!(
            !cb.state.mmq_cache_has_plane_for_test(base, 1, nf),
            "the unfused SwiGLU (no_decode_a_fuse) must not record a pad40 plane"
        );
        cb.exec_ids(&g.nodes[down_id], &[bsw], bdown, None)
            .expect("unfused down matmul executes");
    });
    let want_sw = cb.copy_to_host(bsw).expect("read unfused swiglu output");
    let want = cb.copy_to_host(bdown).expect("read unfused down output");
    assert_eq!(want_sw.len(), nf, "unfused swiglu output length");
    assert_eq!(want.len(), od, "unfused down output length");
    assert!(
        want.iter().any(|v| *v != 0.0),
        "the unfused down output is all zero (synthetic input collapsed)"
    );

    // --- arm B: fused decode producer ---
    crate::config::with_config(cfg.clone(), || {
        cb.exec_ids(&g.nodes[sw_id], &[bgate, bup], bsw, None)
            .expect("fused SwiGLU executes");
        let base = cb.ptr_of(bsw).expect("swiglu output ptr") as usize;
        assert!(
            cb.state.mmq_cache_has_plane_for_test(base, 1, nf),
            "the fused SwiGLU producer must record the pad40 plane at its output pointer"
        );
    });
    let got_sw = cb.copy_to_host(bsw).expect("read fused swiglu output");
    assert!(
        same_bits(&got_sw, &want_sw),
        "the fused SwiGLU f32 output differs from swiglu_f32"
    );

    // --- probe: clobber the f32 output, then run the matmul; the recorded
    //     plane (still keyed at the SwiGLU output pointer) must be what the
    //     down projection reads.
    let garbage: Vec<f32> = got_sw.iter().map(|v| -v + 0.5).collect();
    cb.write_host(bsw, &garbage).unwrap();
    let readback = cb.copy_to_host(bsw).expect("read back garbage");
    assert!(
        same_bits(&readback, &garbage),
        "the overwritten f32 SwiGLU buffer did not take the garbage write"
    );
    crate::config::with_config(cfg.clone(), || {
        cb.exec_ids(&g.nodes[down_id], &[bsw], bdown, None)
            .expect("fused down matmul (probe) executes");
    });
    let got = cb.copy_to_host(bdown).expect("read probe down output");
    let diff = want
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        diff,
        0,
        "Op::SwiGLU's decode producer did not preserve the recorded MmqCache plane — \
         {diff}/{} down outputs differ from the unfused reference (the down matmul \
         re-quantized the overwritten f32 buffer)",
        want.len()
    );

    // --- negative control: clearing the cache makes the same call read the
    //     garbage, so the probe above is not vacuous. Clear under the backend's
    //     bound stream — the entry is keyed by the bound stream (#188).
    {
        let _b = cb.bind();
        cb.state.clear_mmq_cache();
    }
    crate::config::with_config(cfg, || {
        cb.exec_ids(&g.nodes[down_id], &[bsw], bdown, None)
            .expect("fused down matmul (cleared cache) executes");
    });
    let cleared = cb.copy_to_host(bdown).expect("read cleared-cache output");
    let diff_cleared = want
        .iter()
        .zip(&cleared)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        diff_cleared > 0,
        "a cleared cache must re-quantize the overwritten f32 SwiGLU output — \
         got 0/{} differing outputs, so the probe is vacuous",
        want.len()
    );
    let _b = cb.bind();
    cb.state.clear_mmq_cache();
}
