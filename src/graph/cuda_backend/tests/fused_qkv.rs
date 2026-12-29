//! #1190: `Op::FusedQKV` preserves the decode `MmqCache` plane its pre-norm
//! recorded.
//!
//! Qwen2's homogeneous-QKV decode spine is `rms_norm` (single-input for layer 0,
//! the #1189 two-input `add_rms_norm` for the rest) → `Op::FusedQKV`: the
//! pre-norm producer writes the pad40 q8_0 plane and records it in the
//! `MmqCache` keyed at its `y` pointer (the fused node's `in_bufs[0]`), and the
//! fused node's internal concat matmul is the unfused chain's single QKV MatMul
//! node, so it must hit that plane. Before #1190 the node cleared the cache, so
//! every layer re-quantized the activation in a standalone launch.
//!
//! The test builds the two-node synthetic decode graph and directly drives
//! `execute_node`:
//!
//! 1. run the producer, read the norm output, run `FusedQKV` with the f32 buffer
//!    intact → the reference concat output (zero biases, position 0, so the
//!    epilogue leaves q/k/v bits unchanged and the output buffer is the pure
//!    concat-matmul result);
//! 2. re-run the producer (fresh plane at the same pointer), overwrite the f32
//!    norm output with garbage, run `FusedQKV` again and read the concat output.
//!
//! With the node in the preserve set the matmul consumes the recorded plane and
//! the output is bit-identical to step 1; if the cache were cleared the matmul
//! would re-quantize the garbage buffer and the outputs would differ. The cache
//! entry itself must also still be keyed at the norm output pointer after the
//! node. Dropping `Op::FusedQKV` from the preserve set turns the test red.
//!
//! All three KV layouts are covered: f32, f16 and packed q8_0 (the last takes
//! the `attn_bias_rope_store_q8_0` epilogue, which also never reads the
//! activation plane).

use super::*;
use crate::graph::backend::Backend as _;
use crate::graph::builder::GraphBuilder;
use crate::graph::kvformat::KvFormat;
use crate::graph::ops::{FusedQkvMeta, Op};
use crate::graph::ComputeGraph;
use crate::tensor::{Tensor, TensorType};
use crate::vec_ops::RopeStyle;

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

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Q8_0 rows for the concat `[wq|wk|wv]` matrix: f16 scale 0.01..0.02 plus
/// signed payloads, the same synthetic shape `add_rms`'s weights use.
fn q8_0_weight_bytes(od: usize, d: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(od * (d / 32) * 34);
    for r in 0..od {
        for b in 0..(d / 32) {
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

fn synthetic_graph(
    d: usize,
    nqt: usize,
    nkt: usize,
    hd: usize,
    nh: usize,
    nk: usize,
) -> (ComputeGraph, usize, usize) {
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, 1, 1, 1], DType::F32);
    let pos = b.input("pos", [1, 1, 1, 1], DType::I32);
    let mut norm = Tensor::new(TensorType::F32, &[d as i64, 1, 1, 1]);
    norm.name = "fusedqkv_syn_norm".to_string();
    let y = b.rms_norm(x, Some(&norm), 1e-5);
    let qkv = b.fused_qkv(
        y,
        pos,
        0,
        FusedQkvMeta {
            qkv_weight: "fusedqkv_syn_qkv".to_string(),
            bias_q: Some("fusedqkv_syn_bq".to_string()),
            bias_k: Some("fusedqkv_syn_bk".to_string()),
            bias_v: Some("fusedqkv_syn_bv".to_string()),
            weight_ttype: TensorType::Q8_0,
            in_dim: d,
            nqt,
            nkt,
            hd,
            nh,
            nk,
            freq_base: 10000.0,
            freq_scale: 1.0,
            rope_style: RopeStyle::NonInterleaved,
            freqs: None,
            kv_elems: nkt * 64,
            row_elems: KvFormat::F16.row_elems(nkt),
        },
    );
    let g = b.build();
    let norm_id = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::RmsNorm { .. }))
        .expect("rms_norm node")
        .id;
    let qkv_id = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::FusedQKV { .. }))
        .expect("fused_qkv node")
        .id;
    (g, norm_id, qkv_id)
}

/// One layout's probe: returns nothing; panics with the layout label on failure.
fn fused_qkv_preserves_plane(layout: i32, label: &str) {
    let d = 512usize;
    let hd = 64usize;
    let nh = 8usize;
    let nk = 2usize;
    let nqt = nh * hd;
    let nkt = nk * hd;
    let od_total = nqt + 2 * nkt;

    let st = crate::cuda::CudaState::get().expect("CUDA state");
    st.register_weight("fusedqkv_syn_norm", &f32_bytes(&vec![1.0f32; d]));
    st.register_weight("fusedqkv_syn_qkv", &q8_0_weight_bytes(od_total, d));
    st.register_weight("fusedqkv_syn_bq", &f32_bytes(&vec![0.0f32; nqt]));
    st.register_weight("fusedqkv_syn_bk", &f32_bytes(&vec![0.0f32; nkt]));
    st.register_weight("fusedqkv_syn_bv", &f32_bytes(&vec![0.0f32; nkt]));

    let (g, norm_id, qkv_id) = synthetic_graph(d, nqt, nkt, hd, nh, nk);
    let qkv = &g.nodes[qkv_id];
    assert_eq!(
        qkv.src.len(),
        3,
        "{label}: fused_qkv takes [normed, positions, cells]"
    );
    let mut cb = pool().expect("CUDA backend");
    cb.set_kv_layout_for_test(layout);
    let x = gen(d, 0x1190_0001);
    let bx = cb.alloc_buffer(d);
    let bpos = cb.alloc_buffer(4);
    let bcells = cb.alloc_buffer(4);
    let bnorm = cb.alloc_buffer(d);
    let bqkv = cb.alloc_buffer(od_total);
    let bk = cb.alloc_buffer(nkt * 4);
    let bv = cb.alloc_buffer(nkt * 4);
    cb.write_host(bx, &x).unwrap();
    // positions[0] = 0 and cells[0] = 0 as i32-bit-pattern f32 words: position 0
    // makes the RoPE factor cos=1/sin=0 (q and k unchanged), and row 0 is the
    // first KV cell.
    cb.write_host(bpos, &[0.0f32]).unwrap();
    cb.write_host(bcells, &[0.0f32]).unwrap();

    // Step 1 — reference: producer → fused node with the f32 norm output intact.
    cb.exec_ids(&g.nodes[norm_id], &[bx], bnorm, None)
        .unwrap_or_else(|e| panic!("{label}: rms_norm failed: {e}"));
    let ynorm = cb.copy_to_host(bnorm).expect("read norm output");
    assert!(
        ynorm.iter().any(|v| *v != 0.0),
        "{label}: the norm output is all zero (synthetic input collapsed)"
    );
    cb.exec_ids(
        &g.nodes[qkv_id],
        &[bnorm, bpos, bcells],
        bqkv,
        Some((bk, bv)),
    )
    .unwrap_or_else(|e| panic!("{label}: fused_qkv reference failed: {e}"));
    let want = cb.copy_to_host(bqkv).expect("read reference concat output");
    assert_eq!(want.len(), od_total, "{label}: concat output length");
    assert!(
        want.iter().any(|v| *v != 0.0),
        "{label}: the reference concat output is all zero"
    );

    // Step 2 — cache probe: re-run the producer so a fresh plane is recorded at
    // the same pointer, clobber the f32 buffer, then run the fused node. A
    // preserved plane makes the concat matmul read the recorded q8 plane
    // (bitwise equal to step 1); a cleared cache would re-quantize the garbage.
    cb.exec_ids(&g.nodes[norm_id], &[bx], bnorm, None)
        .expect("rms_norm (probe)");
    let garbage: Vec<f32> = ynorm.iter().map(|v| -v + 0.5).collect();
    cb.write_host(bnorm, &garbage).unwrap();
    cb.exec_ids(
        &g.nodes[qkv_id],
        &[bnorm, bpos, bcells],
        bqkv,
        Some((bk, bv)),
    )
    .unwrap_or_else(|e| panic!("{label}: fused_qkv probe failed: {e}"));
    let got = cb.copy_to_host(bqkv).expect("read probe concat output");
    assert_eq!(got.len(), want.len(), "{label}: probe output length");
    let diff = want
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        diff,
        0,
        "{label}: Op::FusedQKV did not preserve the recorded MmqCache plane — \
         {diff}/{} concat outputs differ from the reference (the internal concat \
         matmul re-quantized the overwritten f32 buffer)",
        want.len()
    );
    let base = cb.ptr_of(bnorm).expect("norm buffer ptr") as usize;
    assert!(
        cb.state.mmq_cache_has_plane_for_test(base, 1, d),
        "{label}: the pad40 plane must still be recorded at the norm output pointer after Op::FusedQKV"
    );
}

/// #1190: `Op::FusedQKV` keeps the `MmqCache` plane its pre-norm recorded, on
/// every KV layout (f32, f16, packed q8_0).
#[test]
fn fused_qkv_preserves_the_pre_norm_plane() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    for (layout, label) in [
        (crate::cuda::KV_LAYOUT_F32, "f32 KV"),
        (crate::cuda::KV_LAYOUT_F16, "f16 KV"),
        (crate::cuda::KV_LAYOUT_Q8_0, "packed q8_0 KV"),
    ] {
        fused_qkv_preserves_plane(layout, label);
    }
}
