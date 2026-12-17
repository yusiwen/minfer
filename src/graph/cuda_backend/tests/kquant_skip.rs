//! #1013: K-quant producer skip-write (mode 2) strict window and mode-1 fallback.
//!
//! Mode 1 (`fused_a_transposed`) writes the f32 output, so it may tolerate a
//! looser topology query. Mode 2 promises that output is dead and therefore
//! needs a direct/contiguous CUDA Q4_K/Q6_K MatMul group, registered consumer
//! weights, and a producer that is not a graph output. These gates exercise
//! the backend map and the dispatch sentinel: only the strict window skips the
//! f32 write; every rejected shape falls back to mode 1, which writes it.
//! #1017 adds the Q4_K NB consumer-path prerequisite: mode 2 also requires
//! `mmq_raw_kd == 8`, and a kd=4 prefill must fall back to mode 1 instead of
//! hitting the dead-write refusal.

use super::*;
use crate::config::EngineConfig;
use crate::graph::ComputeGraph;

fn kquant_base_cfg() -> EngineConfig {
    let mut cfg = crate::config::get().clone();
    cfg.mmq = true;
    cfg.mmq_raw = true;
    cfg.mmq_raw_nb = true;
    cfg.mmq_a_transpose = true;
    cfg.mmq_q6k_nb = true;
    cfg.mmq_a_fuse = 2;
    cfg.no_prefill_gemm = false;
    cfg.graph_dump = None;
    cfg.dump_dir = None;
    cfg
}

/// #1013: save/restore the process-wide NB-BT-only flag around a mode-2 test.
/// Other tests register non-Q4_K/Q6_K weights and clear the flag; this guard
/// keeps the mode-2 dispatch tests independent of test order and restores the
/// prior value on exit (including panic unwinding).
struct NbBtGuard {
    prev: bool,
}

impl NbBtGuard {
    fn mode2() -> Self {
        let st = crate::cuda::CudaState::get().expect("device initialized by the caller");
        let prev = st.mmq_nb_bt_only_for_test();
        st.set_mmq_nb_bt_only_for_test(true);
        Self { prev }
    }
}

impl Drop for NbBtGuard {
    fn drop(&mut self) {
        if let Some(st) = crate::cuda::CudaState::get() {
            st.set_mmq_nb_bt_only_for_test(self.prev);
        }
    }
}

fn kweight(name: &str, id: usize, od: usize, ttype: TensorType) -> Tensor {
    let mut w = Tensor::new(ttype, &[id as i64, od as i64, 1, 1]);
    w.name = name.to_string();
    w
}

fn kquant_block_bytes(ttype: TensorType) -> usize {
    match ttype {
        TensorType::Q4_K => 144,
        TensorType::Q5_K => 176,
        TensorType::Q6_K => 210,
        other => panic!("kquant_skip: unsupported test weight {other:?}"),
    }
}

fn register_kweight(cb: &CudaBackend, name: &str, id: usize, od: usize, ttype: TensorType) {
    let raw = vec![0u8; od * (id / 256) * kquant_block_bytes(ttype)];
    cb.state.register_weight(name, &raw);
}

fn register_norm_weight(cb: &CudaBackend, name: &str, d: usize) {
    let raw: Vec<u8> = vec![1.0f32; d]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cb.state.register_weight(name, &raw);
}

fn norm_tensor(name: &str, d: usize) -> Tensor {
    let mut w = Tensor::new(TensorType::F32, &[d as i64, 1, 1, 1]);
    w.name = name.to_string();
    w
}

fn cuda_nodes(g: &mut ComputeGraph, ids: &[NodeId]) {
    for &id in ids {
        g.nodes[id].backend = Some(crate::graph::Backend::CUDA);
    }
}

fn sentinel(n: usize) -> Vec<f32> {
    vec![f32::from_bits(0x5A5A_5A5A); n]
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Good,
    CpuConsumer,
    DirectView,
    ProducerOutput,
    Interleaved,
    Q5KConsumer,
    Unregistered,
    TransposedB,
}

impl Shape {
    fn registered_weight(self) -> Option<TensorType> {
        match self {
            Shape::Unregistered => None,
            Shape::Q5KConsumer => Some(TensorType::Q5_K),
            _ => Some(TensorType::Q4_K),
        }
    }
}

fn build_rms(
    cb: &mut CudaBackend,
    shape: Shape,
    name: &str,
    d: usize,
    nt: usize,
    od: usize,
) -> (ComputeGraph, NodeId) {
    if let Some(ttype) = shape.registered_weight() {
        register_kweight(cb, name, d, od, ttype);
    }
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let nw = norm_tensor(&format!("{name}_norm"), d);
    register_norm_weight(cb, &nw.name, d);
    let rn = b.rms_norm(x, Some(&nw), 1e-6);
    let (consumer, extra) = match shape {
        Shape::DirectView => {
            let view = b.split_parts(rn, &[d])[0];
            let m = b.matmul(view, &kweight(name, d, od, TensorType::Q4_K), None);
            (m, Some(view))
        }
        Shape::Interleaved => {
            let unrelated = b.add(x, x);
            let m = b.matmul(rn, &kweight(name, d, od, TensorType::Q4_K), None);
            (m, Some(unrelated))
        }
        _ => {
            let ttype = shape.registered_weight().unwrap_or(TensorType::Q4_K);
            let m = b.matmul(rn, &kweight(name, d, od, ttype), None);
            (m, None)
        }
    };
    b.output(consumer);
    if shape == Shape::ProducerOutput {
        b.output(rn);
    }
    if shape == Shape::Interleaved {
        if let Some(e) = extra {
            b.output(e);
        }
    }
    let mut g = b.build();
    let mut cuda_ids = vec![rn, consumer];
    if let Some(e) = extra {
        cuda_ids.push(e);
    }
    if shape == Shape::CpuConsumer {
        cuda_nodes(&mut g, &[rn]);
        g.nodes[consumer].backend = Some(crate::graph::Backend::CPU);
    } else {
        cuda_nodes(&mut g, &cuda_ids);
    }
    if shape == Shape::TransposedB {
        g.nodes[consumer].op = crate::graph::ops::Op::MatMul { transpose_b: true };
    }
    cb.set_fused_a_map(&g);
    (g, rn)
}

fn build_swiglu(
    cb: &mut CudaBackend,
    shape: Shape,
    name: &str,
    d: usize,
    nt: usize,
    od: usize,
) -> (ComputeGraph, NodeId) {
    if let Some(ttype) = shape.registered_weight() {
        register_kweight(cb, name, d, od, ttype);
    }
    let mut b = GraphBuilder::new();
    let gate = b.input("gate", [d, nt, 1, 1], DType::F32);
    let up = b.input("up", [d, nt, 1, 1], DType::F32);
    let sw = b.swiglu(gate, up);
    let (consumer, extra) = match shape {
        Shape::DirectView => {
            let view = b.split_parts(sw, &[d])[0];
            let m = b.matmul(view, &kweight(name, d, od, TensorType::Q4_K), None);
            (m, Some(view))
        }
        Shape::Interleaved => {
            let unrelated = b.add(gate, up);
            let m = b.matmul(sw, &kweight(name, d, od, TensorType::Q4_K), None);
            (m, Some(unrelated))
        }
        _ => {
            let ttype = shape.registered_weight().unwrap_or(TensorType::Q4_K);
            let m = b.matmul(sw, &kweight(name, d, od, ttype), None);
            (m, None)
        }
    };
    b.output(consumer);
    if shape == Shape::ProducerOutput {
        b.output(sw);
    }
    if shape == Shape::Interleaved {
        if let Some(e) = extra {
            b.output(e);
        }
    }
    let mut g = b.build();
    let mut cuda_ids = vec![sw, consumer];
    if let Some(e) = extra {
        cuda_ids.push(e);
    }
    if shape == Shape::CpuConsumer {
        cuda_nodes(&mut g, &[sw]);
        g.nodes[consumer].backend = Some(crate::graph::Backend::CPU);
    } else {
        cuda_nodes(&mut g, &cuda_ids);
    }
    if shape == Shape::TransposedB {
        g.nodes[consumer].op = crate::graph::ops::Op::MatMul { transpose_b: true };
    }
    cb.set_fused_a_map(&g);
    (g, sw)
}

/// #1013: the strict map requires a direct/contiguous CUDA Q4_K/Q6_K MatMul
/// group, registered weights, and a non-output producer. The loose mode-1 map
/// stays true for every rejected shape, so the rejection really is the new
/// window and not a lost fusion.
#[test]
fn kquant_skip_map_requires_direct_contiguous_cuda_ready_consumers() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _nbt = NbBtGuard::mode2();
    let d = 256usize;
    let nt = 16usize;
    let od = 32usize;
    let cfg = kquant_base_cfg();

    // Good RMSNorm window: contiguous Q4_K + Q6_K CUDA consumers, both
    // registered, producer not an output.
    register_kweight(&cb, "kq_map_good_q4", d, od, TensorType::Q4_K);
    register_kweight(&cb, "kq_map_good_q6", d, od, TensorType::Q6_K);
    let mut b = GraphBuilder::new();
    let x = b.input("kq_map_good_x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m1 = b.matmul(
        rn,
        &kweight("kq_map_good_q4", d, od, TensorType::Q4_K),
        None,
    );
    let m2 = b.matmul(
        rn,
        &kweight("kq_map_good_q6", d, od, TensorType::Q6_K),
        None,
    );
    b.output(m1);
    b.output(m2);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m1, m2]);
    cb.set_fused_a_map(&g);
    assert!(g.fused_a_is_transposed_only(rn));
    assert!(cb.fused_a_ok(rn));
    assert!(
        cb.fused_a_kquant_skip_ok(rn),
        "Q4_K/Q6_K contiguous CUDA group is the skip window"
    );
    assert_eq!(
        crate::config::with_config(cfg.clone(), || cb.kquant_producer_mode(rn)),
        2,
        "mode 2 is taken only inside the strict window"
    );
    let mut mode1 = cfg.clone();
    mode1.mmq_a_fuse = 1;
    assert_eq!(
        crate::config::with_config(mode1, || cb.kquant_producer_mode(rn)),
        1,
        "mode 1 stays available for the same graph"
    );

    // Good SwiGLU window: one registered Q4_K consumer.
    register_kweight(&cb, "kq_map_sw_good", d, od, TensorType::Q4_K);
    let mut b = GraphBuilder::new();
    let gate = b.input("kq_map_sw_gate", [d, nt, 1, 1], DType::F32);
    let up = b.input("kq_map_sw_up", [d, nt, 1, 1], DType::F32);
    let sw = b.swiglu(gate, up);
    let m = b.matmul(
        sw,
        &kweight("kq_map_sw_good", d, od, TensorType::Q4_K),
        None,
    );
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[sw, m]);
    cb.set_fused_a_map(&g);
    assert!(g.fused_a_is_transposed_only(sw));
    assert!(cb.fused_a_kquant_skip_ok(sw));
    assert_eq!(
        crate::config::with_config(cfg.clone(), || cb.kquant_producer_mode(sw)),
        2
    );

    // Every rejected shape keeps the loose mode-1 query true but is excluded
    // from the strict map and gets mode 1 from the per-node mode helper.
    for shape in [
        Shape::CpuConsumer,
        Shape::DirectView,
        Shape::ProducerOutput,
        Shape::Interleaved,
        Shape::Q5KConsumer,
        Shape::Unregistered,
        Shape::TransposedB,
    ] {
        let (g, rn) = build_rms(&mut cb, shape, &format!("kq_map_rms_{shape:?}"), d, nt, od);
        assert!(
            g.fused_a_is_transposed_only(rn),
            "{shape:?}: the loose mode-1 query still accepts"
        );
        assert!(cb.fused_a_ok(rn), "{shape:?}: loose map");
        assert!(
            !cb.fused_a_kquant_skip_ok(rn),
            "{shape:?}: strict map must reject"
        );
        assert_eq!(
            crate::config::with_config(cfg.clone(), || cb.kquant_producer_mode(rn)),
            1,
            "{shape:?}: mode-2 request must fall back to mode 1"
        );

        let (g, sw) = build_swiglu(&mut cb, shape, &format!("kq_map_sw_{shape:?}"), d, nt, od);
        assert!(
            g.fused_a_is_transposed_only(sw),
            "{shape:?}: SwiGLU loose mode-1 query still accepts"
        );
        assert!(!cb.fused_a_kquant_skip_ok(sw));
        assert_eq!(
            crate::config::with_config(cfg.clone(), || cb.kquant_producer_mode(sw)),
            1
        );
    }
}

/// #1013: the dispatch keeps mode 2 only on the strict window (f32 sentinel
/// untouched) and falls back to mode 1 (f32 overwritten) for every rejected
/// shape, for both RMSNorm and SwiGLU.
#[test]
fn kquant_dispatch_falls_back_to_mode1_outside_the_strict_window() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _nbt = NbBtGuard::mode2();
    let d = 512usize;
    let nt = 16usize;
    let od = 32usize;
    let e = sentinel(d * nt);
    let cfg = kquant_base_cfg();

    for shape in [
        Shape::Good,
        Shape::CpuConsumer,
        Shape::DirectView,
        Shape::ProducerOutput,
        Shape::Interleaved,
    ] {
        let skip = shape == Shape::Good;
        let name = format!("kq_disp_rms_{shape:?}");
        let (g, rn) = build_rms(&mut cb, shape, &name, d, nt, od);
        assert!(cb.fused_a_ok(rn));
        assert_eq!(cb.fused_a_kquant_skip_ok(rn), skip, "{shape:?}: strict map");
        assert_eq!(
            crate::config::with_config(cfg.clone(), || cb.kquant_producer_mode(rn)),
            if skip { 2 } else { 1 },
            "{shape:?}: effective RMSNorm mode"
        );
        let xb = cb.alloc_buffer(d * nt);
        let out = cb.alloc_buffer(d * nt);
        cb.write_host(xb, &vec![1.0f32; d * nt]).unwrap();
        cb.write_host(out, &e).unwrap();
        crate::config::with_config(cfg.clone(), || cb.exec_ids(&g.nodes[rn], &[xb], out, None))
            .unwrap();
        cb.synchronize();
        let got = cb.copy_to_host(out).unwrap();
        assert_eq!(
            same_bits(&got, &e),
            skip,
            "{shape:?}: RMSNorm f32 output is untouched only on the skip window"
        );
        if skip {
            cb.write_host(out, &e).unwrap();
            let mut mode1 = cfg.clone();
            mode1.mmq_a_fuse = 1;
            crate::config::with_config(mode1, || cb.exec_ids(&g.nodes[rn], &[xb], out, None))
                .unwrap();
            cb.synchronize();
            let got = cb.copy_to_host(out).unwrap();
            assert!(
                !same_bits(&got, &e),
                "mode 1 control must write the RMSNorm f32 output"
            );
        }
    }

    for shape in [
        Shape::Good,
        Shape::CpuConsumer,
        Shape::DirectView,
        Shape::ProducerOutput,
        Shape::Interleaved,
    ] {
        let skip = shape == Shape::Good;
        let name = format!("kq_disp_sw_{shape:?}");
        let (g, sw) = build_swiglu(&mut cb, shape, &name, d, nt, od);
        assert!(cb.fused_a_ok(sw));
        assert_eq!(cb.fused_a_kquant_skip_ok(sw), skip, "{shape:?}: strict map");
        assert_eq!(
            crate::config::with_config(cfg.clone(), || cb.kquant_producer_mode(sw)),
            if skip { 2 } else { 1 },
            "{shape:?}: effective SwiGLU mode"
        );
        let gb = cb.alloc_buffer(d * nt);
        let ub = cb.alloc_buffer(d * nt);
        let out = cb.alloc_buffer(d * nt);
        cb.write_host(gb, &vec![0.5f32; d * nt]).unwrap();
        cb.write_host(ub, &vec![0.25f32; d * nt]).unwrap();
        cb.write_host(out, &e).unwrap();
        crate::config::with_config(cfg.clone(), || {
            cb.exec_ids(&g.nodes[sw], &[gb, ub], out, None)
        })
        .unwrap();
        cb.synchronize();
        let got = cb.copy_to_host(out).unwrap();
        assert_eq!(
            same_bits(&got, &e),
            skip,
            "{shape:?}: SwiGLU f32 output is untouched only on the skip window"
        );
    }
}

/// #1017: mode 2's Q4_K NB consumer path exists only at `mmq_raw_kd == 8`.
/// Any other `MINFER_MMQ_RAW_KD` must degrade the global mode to 1 so the
/// producer writes the f32 output the native Q4_K fallback re-quantizes.
#[test]
fn kquant_mode2_requires_raw_kd_8() {
    let Some(cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _nbt = NbBtGuard::mode2();
    let base = kquant_base_cfg();
    for (kd, want) in [(8i32, 2u8), (4, 1), (12, 1)] {
        let mut cfg = base.clone();
        cfg.mmq_raw_kd = kd;
        assert_eq!(
            crate::config::with_config(cfg, || cb.state.mmq_a_fuse_mode()),
            want,
            "MINFER_MMQ_RAW_KD={kd}"
        );
    }
}

/// #1017: execute the actual producer + Q4_K consumer pair at kd=4. Before the
/// gate fix the producer skips the f32 write while the consumer falls to
/// native requantize, which the dead-write guard refuses; after the fix the
/// producer falls back to mode 1 and the pair succeeds. The kd=8 control keeps
/// the mode-2 skip path and the NB consumer.
#[test]
fn kquant_kd4_prefill_falls_back_to_mode1_without_dead_write_refusal() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _nbt = NbBtGuard::mode2();
    let d = 512usize;
    let nt = 16usize;
    let od = 32usize;
    let e = sentinel(d * nt);
    let out_e = sentinel(od * nt);
    let (g, rn) = build_rms(&mut cb, Shape::Good, "kq_kd_pair", d, nt, od);
    let m = g
        .nodes
        .iter()
        .find(|n| n.src.contains(&rn) && matches!(n.op, crate::graph::ops::Op::MatMul { .. }))
        .expect("the good window has a MatMul consumer")
        .id;
    assert!(cb.fused_a_kquant_skip_ok(rn));

    let xb = cb.alloc_buffer(d * nt);
    let mid = cb.alloc_buffer(d * nt);
    let out = cb.alloc_buffer(od * nt);
    let mut cfg8 = kquant_base_cfg();
    cfg8.mmq_raw_kd = 8;
    let mut cfg4 = kquant_base_cfg();
    cfg4.mmq_raw_kd = 4;

    assert_eq!(
        crate::config::with_config(cfg8.clone(), || cb.kquant_producer_mode(rn)),
        2,
        "kd=8 keeps the strict-window mode 2"
    );
    assert_eq!(
        crate::config::with_config(cfg4.clone(), || cb.kquant_producer_mode(rn)),
        1,
        "kd=4 must decline mode 2 for the kd==8 consumer path"
    );

    // Control: kd=8 keeps the skip; the Q4_K NB consumer hits the mode-2 cache.
    cb.write_host(xb, &vec![1.0f32; d * nt]).unwrap();
    cb.write_host(mid, &e).unwrap();
    cb.write_host(out, &out_e).unwrap();
    cb.state.clear_mmq_cache();
    let r8 = crate::config::with_config(cfg8, || {
        cb.exec_ids(&g.nodes[rn], &[xb], mid, None)?;
        cb.exec_ids(&g.nodes[m], &[mid], out, None)
    });
    assert!(r8.is_ok(), "kd=8 mode-2 pair failed: {r8:?}");
    cb.synchronize();
    let mid8 = cb.copy_to_host(mid).unwrap();
    assert!(
        same_bits(&mid8, &e),
        "kd=8 mode 2 must leave the producer f32 output untouched"
    );

    // Regression: kd=4 must fall back to mode 1, write the f32 output, and let
    // the Q4_K consumer take the native requantize path without a dead-write
    // refusal.
    cb.write_host(mid, &e).unwrap();
    cb.write_host(out, &out_e).unwrap();
    cb.state.clear_mmq_cache();
    let r4 = crate::config::with_config(cfg4, || {
        cb.exec_ids(&g.nodes[rn], &[xb], mid, None)?;
        cb.exec_ids(&g.nodes[m], &[mid], out, None)
    });
    assert!(r4.is_ok(), "kd=4 mode-1 fallback pair failed: {r4:?}");
    cb.synchronize();
    let mid4 = cb.copy_to_host(mid).unwrap();
    assert!(
        !same_bits(&mid4, &e),
        "kd=4 mode 1 must write the producer f32 output"
    );
}
