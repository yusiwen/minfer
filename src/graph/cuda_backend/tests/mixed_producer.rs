//! #1087: mixed legacy+Q8_0 producer window — map strictness and mode-1 dispatch.
//!
//! Qwen2.5-0.5B HF Q4_K_M/Q5_K_M keep 12 `attn_v` layers in Q8_0 while q/k are
//! legacy q5_0/q5_1. Their `attn_norm` producer therefore has a mixed
//! `[legacy, legacy, Q8_0]` direct consumer group. The strict mixed window
//! admits it to the mode-1 `fused_a_transposed` map only: the producer writes
//! f32 (for v) plus the transposed pad40_t plane (for q/k), q/k hit the
//! MmqCache, and v keeps its existing Q8_0 panel path. The mixed node must
//! never enter the skip map, and a forced mode-2 request must still run mode 1.

use super::*;
use crate::config::EngineConfig;
use crate::graph::ComputeGraph;
use crate::quantize::QuantTarget;

fn mixed_base_cfg() -> EngineConfig {
    let mut cfg = crate::config::get().clone();
    cfg.mmq = true;
    cfg.mmq_raw = true;
    cfg.mmq_raw_nb = true;
    cfg.mmq_a_transpose = true;
    cfg.mmq_q6k_nb = true;
    cfg.mmq_q5k_nb = true;
    cfg.mmq_legacy_nb = true;
    cfg.mmq_q80_pad48 = true;
    cfg.mmq_a_fuse = 1;
    cfg.mmq_raw_kd = 8;
    cfg.no_prefill_gemm = false;
    cfg.graph_dump = None;
    cfg.dump_dir = None;
    cfg
}

/// Save/restore the process-wide NB-BT-only flag around a forced mode-2 run.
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

fn weight_tensor(name: &str, ttype: TensorType, id: usize, od: usize) -> Tensor {
    let mut w = Tensor::new(ttype, &[id as i64, od as i64, 1, 1]);
    w.name = name.to_string();
    w
}

fn norm_tensor(name: &str, d: usize) -> Tensor {
    let mut w = Tensor::new(TensorType::F32, &[d as i64, 1, 1, 1]);
    w.name = name.to_string();
    w
}

fn register_norm_weight(cb: &CudaBackend, name: &str, d: usize) {
    let raw: Vec<u8> = vec![1.0f32; d]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cb.state.register_weight(name, &raw);
}

/// Zero-filled map-only weight; only registration and type/dimension matter.
fn register_map_weight(cb: &CudaBackend, name: &str, id: usize, od: usize, ttype: TensorType) {
    let (per_row, block) = match ttype {
        TensorType::Q4_0 => (id / 32, 18),
        TensorType::Q4_1 => (id / 32, 20),
        TensorType::Q5_0 => (id / 32, 22),
        TensorType::Q5_1 => (id / 32, 24),
        TensorType::Q8_0 => (id / 32, 34),
        TensorType::Q4_K => (id / 256, 144),
        TensorType::Q6_K => (id / 256, 210),
        other => panic!("mixed_producer: unsupported map weight {other:?}"),
    };
    cb.state
        .register_weight(name, &vec![0u8; od * per_row * block]);
}

fn register_quant_weight(
    cb: &CudaBackend,
    name: &str,
    id: usize,
    od: usize,
    ttype: TensorType,
) -> Tensor {
    let target = match ttype {
        TensorType::Q5_0 => QuantTarget::Q5_0,
        TensorType::Q8_0 => QuantTarget::Q8_0,
        other => panic!("mixed_producer: unsupported execution weight {other:?}"),
    };
    let mut raw = Vec::new();
    for r in 0..od {
        let row: Vec<f32> = (0..id)
            .map(|i| (((r * 131 + i * 37) % 23) as f32 - 11.0) / 9.0)
            .collect();
        raw.extend_from_slice(&crate::quantize::quantize_row(target, &row));
    }
    cb.state.register_weight(name, &raw);
    if ttype == TensorType::Q8_0 {
        cb.state.register_weight_q80_pad48(name, &raw, od, id);
    }
    weight_tensor(name, ttype, id, od)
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

fn map_with(cb: &mut CudaBackend, g: &ComputeGraph, cfg: &EngineConfig) {
    crate::config::with_config(cfg.clone(), || cb.set_fused_a_map(g));
}

#[derive(Clone, Copy, Default)]
struct MapOpts {
    q8_unregistered: bool,
    q8_cpu: bool,
    q8_transposed: bool,
    legacy_unregistered: bool,
    legacy_cpu: bool,
    legacy_transposed: bool,
    interleaved: bool,
    extra_non_matmul: bool,
}

const MAP_NT: usize = 16;

/// Build `x -> rms_norm -> MatMul*` with the given `(type, weight in_dim,
/// out_dim)` consumer specs. Weight names are unique per `tag`.
fn build_map_group(
    cb: &CudaBackend,
    tag: &str,
    dim: usize,
    specs: &[(TensorType, usize, usize)],
    opts: MapOpts,
) -> (ComputeGraph, NodeId, Vec<NodeId>) {
    build_map_group_impl(cb, tag, dim, specs, opts, false)
}

/// SwiGLU counterpart of [`build_map_group`]: `gate/up -> swiglu -> MatMul*`.
fn build_swiglu_map_group(
    cb: &CudaBackend,
    tag: &str,
    dim: usize,
    specs: &[(TensorType, usize, usize)],
    opts: MapOpts,
) -> (ComputeGraph, NodeId, Vec<NodeId>) {
    build_map_group_impl(cb, tag, dim, specs, opts, true)
}

fn build_map_group_impl(
    cb: &CudaBackend,
    tag: &str,
    dim: usize,
    specs: &[(TensorType, usize, usize)],
    opts: MapOpts,
    swiglu: bool,
) -> (ComputeGraph, NodeId, Vec<NodeId>) {
    let mut weights = Vec::new();
    for (i, &(ttype, in_dim, out_dim)) in specs.iter().enumerate() {
        let name = format!("{tag}_w{i}");
        let is_legacy = matches!(
            ttype,
            TensorType::Q4_0 | TensorType::Q4_1 | TensorType::Q5_0 | TensorType::Q5_1
        );
        if !((ttype == TensorType::Q8_0 && opts.q8_unregistered)
            || (is_legacy && opts.legacy_unregistered))
        {
            register_map_weight(cb, &name, in_dim, out_dim, ttype);
        }
        weights.push(weight_tensor(&name, ttype, in_dim, out_dim));
    }
    let mut b = GraphBuilder::new();
    let x = b.input("x", [dim, MAP_NT, 1, 1], DType::F32);
    let rn = if swiglu {
        let up = b.input("up", [dim, MAP_NT, 1, 1], DType::F32);
        b.swiglu(x, up)
    } else {
        b.rms_norm(x, None, 1e-6)
    };
    if opts.interleaved {
        let unrelated = b.add(x, x);
        b.output(unrelated);
    }
    let mut cons = Vec::new();
    for w in &weights {
        cons.push(b.matmul(rn, w, None));
    }
    let extra = if opts.extra_non_matmul {
        Some(b.add(rn, rn))
    } else {
        None
    };
    for &c in &cons {
        b.output(c);
    }
    if let Some(e) = extra {
        b.output(e);
    }
    let mut g = b.build();
    let mut ids = vec![rn];
    ids.extend(cons.iter().copied());
    if let Some(e) = extra {
        ids.push(e);
    }
    cuda_nodes(&mut g, &ids);
    for (i, &(ttype, _, _)) in specs.iter().enumerate() {
        let cid = cons[i];
        if ttype == TensorType::Q8_0 {
            if opts.q8_cpu {
                g.nodes[cid].backend = Some(crate::graph::Backend::CPU);
            }
            if opts.q8_transposed {
                g.nodes[cid].op = crate::graph::ops::Op::MatMul { transpose_b: true };
            }
        } else if matches!(
            ttype,
            TensorType::Q4_0 | TensorType::Q4_1 | TensorType::Q5_0 | TensorType::Q5_1
        ) {
            if opts.legacy_cpu {
                g.nodes[cid].backend = Some(crate::graph::Backend::CPU);
            }
            if opts.legacy_transposed {
                g.nodes[cid].op = crate::graph::ops::Op::MatMul { transpose_b: true };
            }
        }
    }
    (g, rn, cons)
}

fn assert_not_mixed(
    cb: &mut CudaBackend,
    cfg: &EngineConfig,
    label: &str,
    dim: usize,
    specs: &[(TensorType, usize, usize)],
    opts: MapOpts,
) {
    let (g, rn, _) = build_map_group(cb, label, dim, specs, opts);
    map_with(cb, &g, cfg);
    assert!(
        !cb.fused_a_ok(rn),
        "{label}: must not enter the mixed producer window"
    );
    assert!(
        !cb.fused_a_kquant_skip_ok(rn),
        "{label}: must never enter the skip map"
    );
    assert!(
        !cb.fused_a_q80_ok(rn),
        "{label}: not an all-q8_0 producer group"
    );
}

#[test]
fn mixed_producer_window_map_is_strict_and_mode1_only() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let cfg = mixed_base_cfg();
    let mut cfg0 = cfg.clone();
    cfg0.mmq_a_fuse = 0;
    let mut cfg1 = cfg.clone();
    cfg1.mmq_a_fuse = 1;
    let mut cfg2 = cfg.clone();
    cfg2.mmq_a_fuse = 2;
    let mut off = cfg.clone();
    off.mmq_legacy_nb = false;

    for (label, legacy) in [
        ("mixed_q50", TensorType::Q5_0),
        ("mixed_q51", TensorType::Q5_1),
    ] {
        let (g, rn, _) = build_map_group(
            &cb,
            label,
            896,
            &[
                (legacy, 896, 896),
                (legacy, 896, 128),
                (TensorType::Q8_0, 896, 128),
            ],
            MapOpts::default(),
        );
        map_with(&mut cb, &g, &cfg1);
        assert!(
            cb.fused_a_ok(rn),
            "{label}: mixed [legacy, legacy, Q8_0] must fuse in mode 1"
        );
        assert!(
            !cb.fused_a_kquant_skip_ok(rn),
            "{label}: mixed group is never skip-eligible"
        );
        assert!(
            !cb.fused_a_q80_ok(rn),
            "{label}: mixed group is not an all-q8_0 fusion"
        );
        assert!(
            !g.fused_a_is_transposed_only(rn),
            "{label}: graph query stays legacy/K-quant only"
        );
        assert!(
            !g.fused_a_is_q80_only(rn),
            "{label}: graph query stays all-q8_0 only"
        );
        assert_eq!(
            crate::config::with_config(cfg0.clone(), || cb.kquant_producer_mode(rn)),
            0,
            "{label}: mode 0 disables the producer"
        );
        assert_eq!(
            crate::config::with_config(cfg1.clone(), || cb.kquant_producer_mode(rn)),
            1,
            "{label}: mode 1 is the effective mode"
        );
        let _nbt = NbBtGuard::mode2();
        assert_eq!(
            crate::config::with_config(cfg2.clone(), || cb.state.mmq_a_fuse_mode()),
            2,
            "{label}: the forced mode-2 setup must actually select mode 2"
        );
        assert_eq!(
            crate::config::with_config(cfg2.clone(), || cb.kquant_producer_mode(rn)),
            1,
            "{label}: forced mode 2 must degrade to mode 1"
        );
        drop(_nbt);
        map_with(&mut cb, &g, &off);
        assert!(
            !cb.fused_a_ok(rn),
            "{label}: legacy gates off must disable the mixed window"
        );
    }

    // A mixed group at a whole-256 width still takes the mode-1 legacy arm, not
    // the all-Q8_0 producer arm.
    let (g, rn, _) = build_map_group(
        &cb,
        "mixed_whole",
        512,
        &[(TensorType::Q5_0, 512, 32), (TensorType::Q8_0, 512, 32)],
        MapOpts::default(),
    );
    map_with(&mut cb, &g, &cfg1);
    assert!(
        cb.fused_a_ok(rn),
        "mixed whole-256 must also fuse in mode 1"
    );
    assert!(
        !cb.fused_a_kquant_skip_ok(rn),
        "mixed whole-256 stays out of skip"
    );
    assert!(
        !cb.fused_a_q80_ok(rn),
        "mixed whole-256 is not an all-q8_0 group"
    );

    // SwiGLU shares the strict window: a mixed down-projection group is
    // mode-1 fused for the same cache-ordering reason.
    let (g, sw, _) = build_swiglu_map_group(
        &cb,
        "swiglu_mixed",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts::default(),
    );
    map_with(&mut cb, &g, &cfg1);
    assert!(
        cb.fused_a_ok(sw),
        "SwiGLU mixed [legacy, Q8_0] must fuse in mode 1"
    );
    assert!(
        !cb.fused_a_kquant_skip_ok(sw),
        "SwiGLU mixed group is never skip-eligible"
    );
    assert!(
        !cb.fused_a_q80_ok(sw),
        "SwiGLU mixed group is not an all-q8_0 fusion"
    );
    let _nbt = NbBtGuard::mode2();
    assert_eq!(
        crate::config::with_config(cfg2.clone(), || cb.state.mmq_a_fuse_mode()),
        2,
        "SwiGLU forced mode-2 setup must be active"
    );
    assert_eq!(
        crate::config::with_config(cfg2.clone(), || cb.kquant_producer_mode(sw)),
        1,
        "SwiGLU forced mode 2 must degrade to mode 1"
    );
    drop(_nbt);
    let (g, sw, _) = build_swiglu_map_group(
        &cb,
        "swiglu_q80_first",
        896,
        &[(TensorType::Q8_0, 896, 32), (TensorType::Q5_0, 896, 32)],
        MapOpts::default(),
    );
    map_with(&mut cb, &g, &cfg1);
    assert!(
        !cb.fused_a_ok(sw),
        "SwiGLU Q8_0-before-legacy must be rejected"
    );

    // Pure legacy groups keep their existing maps: tail 896 is mode-1 fused,
    // whole-256 512 is also skip-eligible.
    let (g, rn, _) = build_map_group(
        &cb,
        "pure_legacy_tail",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q5_0, 896, 32)],
        MapOpts::default(),
    );
    map_with(&mut cb, &g, &cfg1);
    assert!(cb.fused_a_ok(rn), "pure legacy 896 keeps the mode-1 map");
    assert!(
        !cb.fused_a_kquant_skip_ok(rn),
        "pure legacy 896 stays out of skip"
    );

    let (g, rn, _) = build_map_group(
        &cb,
        "pure_legacy_whole",
        512,
        &[(TensorType::Q5_0, 512, 32), (TensorType::Q5_0, 512, 32)],
        MapOpts::default(),
    );
    map_with(&mut cb, &g, &cfg1);
    assert!(cb.fused_a_ok(rn), "pure legacy 512 keeps the mode-1 map");
    assert!(
        cb.fused_a_kquant_skip_ok(rn),
        "pure legacy 512 keeps the skip map"
    );

    // Pure Q8_0 groups stay on the q8_0 producer map, not the mixed map.
    let (g, rn, _) = build_map_group(
        &cb,
        "pure_q80",
        896,
        &[(TensorType::Q8_0, 896, 32)],
        MapOpts::default(),
    );
    map_with(&mut cb, &g, &cfg1);
    assert!(g.fused_a_is_q80_only(rn));
    assert!(!cb.fused_a_ok(rn), "all-Q8_0 stays out of the mixed map");
    assert!(cb.fused_a_q80_ok(rn), "all-Q8_0 keeps the q8_0 map");

    // Rejections: Q8_0 before legacy (the swz path would overwrite the
    // transposed cache entry before q/k read it), mixed legacy+Q4_K, width
    // mismatch, non-CUDA or unregistered q8, transposed q8, and non-MatMul or
    // interleaved consumers.
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "q80_first",
        896,
        &[
            (TensorType::Q8_0, 896, 32),
            (TensorType::Q5_0, 896, 32),
            (TensorType::Q5_0, 896, 32),
        ],
        MapOpts::default(),
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "q80_middle",
        896,
        &[
            (TensorType::Q5_0, 896, 32),
            (TensorType::Q8_0, 896, 32),
            (TensorType::Q5_0, 896, 32),
        ],
        MapOpts::default(),
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "legacy_plus_q4k",
        512,
        &[(TensorType::Q5_0, 512, 32), (TensorType::Q4_K, 512, 32)],
        MapOpts::default(),
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "dim_mismatch",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 864, 32)],
        MapOpts::default(),
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "q80_cpu",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            q8_cpu: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "q80_unregistered",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            q8_unregistered: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "q80_transposed",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            q8_transposed: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "interleaved",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            interleaved: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "extra_non_matmul",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            extra_non_matmul: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "legacy_cpu",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            legacy_cpu: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "legacy_unregistered",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            legacy_unregistered: true,
            ..MapOpts::default()
        },
    );
    assert_not_mixed(
        &mut cb,
        &cfg1,
        "legacy_transposed",
        896,
        &[(TensorType::Q5_0, 896, 32), (TensorType::Q8_0, 896, 32)],
        MapOpts {
            legacy_transposed: true,
            ..MapOpts::default()
        },
    );
}

struct RunOut {
    mid: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    prepass: u64,
    fused_rms: u64,
    raw_legacy: u64,
    q80_panel: u64,
}

fn build_exec_group(
    cb: &mut CudaBackend,
    tag: &str,
    d: usize,
    nt: usize,
) -> (ComputeGraph, [NodeId; 4]) {
    let qod = d;
    let kod = 128usize;
    let wq = register_quant_weight(cb, &format!("{tag}_q"), d, qod, TensorType::Q5_0);
    let wk = register_quant_weight(cb, &format!("{tag}_k"), d, kod, TensorType::Q5_0);
    let wv = register_quant_weight(cb, &format!("{tag}_v"), d, kod, TensorType::Q8_0);
    let nw = norm_tensor(&format!("{tag}_n"), d);
    register_norm_weight(cb, &nw.name, d);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, Some(&nw), 1e-6);
    let q = b.matmul(rn, &wq, None);
    let k = b.matmul(rn, &wk, None);
    let v = b.matmul(rn, &wv, None);
    b.output(q);
    b.output(k);
    b.output(v);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, q, k, v]);
    (g, [rn, q, k, v])
}

fn run_group(
    cb: &mut CudaBackend,
    cfg: EngineConfig,
    g: &ComputeGraph,
    ids: &[NodeId; 4],
    xb: usize,
    mid: usize,
    qo: usize,
    ko: usize,
    vo: usize,
    mid_init: &[f32],
) -> RunOut {
    cb.write_host(mid, mid_init).unwrap();
    cb.state.clear_mmq_cache();
    crate::testfail::reset_checked();
    crate::config::with_config(cfg, || {
        cb.exec_ids(&g.nodes[ids[0]], &[xb], mid, None)?;
        cb.exec_ids(&g.nodes[ids[1]], &[mid], qo, None)?;
        cb.exec_ids(&g.nodes[ids[2]], &[mid], ko, None)?;
        cb.exec_ids(&g.nodes[ids[3]], &[mid], vo, None)?;
        Ok::<(), String>(())
    })
    .unwrap();
    cb.synchronize();
    RunOut {
        mid: cb.copy_to_host(mid).unwrap(),
        q: cb.copy_to_host(qo).unwrap(),
        k: cb.copy_to_host(ko).unwrap(),
        v: cb.copy_to_host(vo).unwrap(),
        prepass: crate::testfail::checked("cuda_mmq_a_prepass_transposed"),
        fused_rms: crate::testfail::checked("cuda_mmq_a_fuse_rms"),
        raw_legacy: crate::testfail::checked("cuda_mmq_raw_nb_bt_legacy"),
        q80_panel: crate::testfail::checked("cuda_mmq_q80_panel"),
    }
}

#[test]
fn mixed_producer_dispatch_matches_unfused_and_keeps_v_path() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let saved_panel = std::env::var_os("MINFER_MMQ_Q80_PANEL");
    std::env::set_var("MINFER_MMQ_Q80_PANEL", "1");

    let cfg = mixed_base_cfg();
    let mut cfg0 = cfg.clone();
    cfg0.mmq_a_fuse = 0;
    let mut cfg1 = cfg.clone();
    cfg1.mmq_a_fuse = 1;
    let mut cfg2 = cfg.clone();
    cfg2.mmq_a_fuse = 2;
    let d = 896usize;

    for nt in [16usize, 130] {
        let tag = format!("mixed_exec_{nt}");
        let (g, ids) = build_exec_group(&mut cb, &tag, d, nt);
        map_with(&mut cb, &g, &cfg1);
        let rn = ids[0];
        assert!(cb.fused_a_ok(rn), "nt={nt}: mixed producer must be fused");
        assert!(
            !cb.fused_a_kquant_skip_ok(rn),
            "nt={nt}: mixed producer is mode-1 only"
        );
        assert!(!cb.fused_a_q80_ok(rn), "nt={nt}: not an all-q8_0 producer");

        let xb = cb.alloc_buffer(d * nt);
        let mid = cb.alloc_buffer(d * nt);
        let qo = cb.alloc_buffer(d * nt);
        let ko = cb.alloc_buffer(128 * nt);
        let vo = cb.alloc_buffer(128 * nt);
        let xs: Vec<f32> = (0..d * nt)
            .map(|i| ((i * 29) % 17) as f32 / 4.0 - 2.0)
            .collect();
        cb.write_host(xb, &xs).unwrap();
        let e = sentinel(d * nt);

        let r0 = run_group(&mut cb, cfg0.clone(), &g, &ids, xb, mid, qo, ko, vo, &e);
        assert!(
            !same_bits(&r0.mid, &e),
            "nt={nt}: unfused RMSNorm writes f32"
        );
        assert_eq!(
            r0.prepass, 1,
            "nt={nt}: unfused q/k share one standalone prepass"
        );
        assert_eq!(
            r0.fused_rms, 0,
            "nt={nt}: mode 0 must not run the fused producer"
        );
        assert_eq!(
            r0.raw_legacy, 2,
            "nt={nt}: q and k run the legacy raw-NB kernel"
        );
        assert_eq!(r0.q80_panel, 1, "nt={nt}: v runs the Q8_0 panel kernel");

        let r1 = run_group(&mut cb, cfg1.clone(), &g, &ids, xb, mid, qo, ko, vo, &e);
        assert!(
            !same_bits(&r1.mid, &e),
            "nt={nt}: mode 1 writes the f32 producer output"
        );
        assert_eq!(
            r1.prepass, 0,
            "nt={nt}: mode 1 must remove the standalone pad40_t prepass"
        );
        assert_eq!(
            r1.fused_rms, 1,
            "nt={nt}: mode 1 must run the fused RMSNorm producer"
        );
        assert_eq!(
            r1.raw_legacy, 2,
            "nt={nt}: mode 1 keeps both legacy raw-NB consumers"
        );
        assert_eq!(
            r1.q80_panel, 1,
            "nt={nt}: mode 1 keeps the Q8_0 v panel path"
        );
        assert!(
            same_bits(&r1.mid, &r0.mid),
            "nt={nt}: fused f32 output must be bit-identical"
        );
        assert!(
            same_bits(&r1.q, &r0.q),
            "nt={nt}: q output differs from unfused"
        );
        assert!(
            same_bits(&r1.k, &r0.k),
            "nt={nt}: k output differs from unfused"
        );
        assert!(
            same_bits(&r1.v, &r0.v),
            "nt={nt}: v output differs from unfused"
        );

        // Q8_0 panel disabled: v takes its native/f32 path. The mixed producer
        // must still write f32 and elide the legacy prepass; both consumers
        // must produce bit-identical results to the unfused pair.
        let mut cfg0_np = cfg0.clone();
        cfg0_np.mmq_q80_pad48 = false;
        let mut cfg1_np = cfg1.clone();
        cfg1_np.mmq_q80_pad48 = false;
        std::env::set_var("MINFER_MMQ_Q80_PANEL", "0");
        let r0_np = run_group(&mut cb, cfg0_np, &g, &ids, xb, mid, qo, ko, vo, &e);
        let r1_np = run_group(&mut cb, cfg1_np, &g, &ids, xb, mid, qo, ko, vo, &e);
        std::env::set_var("MINFER_MMQ_Q80_PANEL", "1");
        assert_eq!(
            r0_np.prepass, 1,
            "nt={nt}: panel-off unfused pair shares one prepass"
        );
        assert_eq!(
            r0_np.q80_panel, 0,
            "nt={nt}: panel-off v uses the native path"
        );
        assert_eq!(r0_np.raw_legacy, 2);
        assert_eq!(
            r1_np.prepass, 0,
            "nt={nt}: panel-off mode 1 must still elide the legacy prepass"
        );
        assert_eq!(
            r1_np.fused_rms, 1,
            "nt={nt}: panel-off mode 1 runs the fused producer"
        );
        assert_eq!(r1_np.raw_legacy, 2);
        assert_eq!(r1_np.q80_panel, 0, "nt={nt}: panel-off v stays native");
        assert!(
            !same_bits(&r1_np.mid, &e),
            "nt={nt}: panel-off mode 1 must write f32 for the native v path"
        );
        assert!(same_bits(&r1_np.mid, &r0_np.mid));
        assert!(same_bits(&r1_np.q, &r0_np.q));
        assert!(same_bits(&r1_np.k, &r0_np.k));
        assert!(same_bits(&r1_np.v, &r0_np.v));

        let _nbt = NbBtGuard::mode2();
        assert_eq!(
            crate::config::with_config(cfg2.clone(), || cb.state.mmq_a_fuse_mode()),
            2,
            "nt={nt}: forced mode-2 setup must actually select mode 2"
        );
        let r2 = run_group(&mut cb, cfg2.clone(), &g, &ids, xb, mid, qo, ko, vo, &e);
        drop(_nbt);
        assert!(
            !same_bits(&r2.mid, &e),
            "nt={nt}: forced mode 2 must still write the mixed f32 output"
        );
        assert_eq!(
            r2.prepass, 0,
            "nt={nt}: forced mode 2 must not add a standalone prepass"
        );
        assert_eq!(
            r2.fused_rms, 1,
            "nt={nt}: forced mode 2 stays on the mode-1 fused producer"
        );
        assert_eq!(
            r2.raw_legacy, 2,
            "nt={nt}: forced mode 2 keeps the legacy raw-NB path"
        );
        assert_eq!(
            r2.q80_panel, 1,
            "nt={nt}: forced mode 2 keeps the Q8_0 v panel path"
        );
        assert!(
            same_bits(&r2.mid, &r0.mid),
            "nt={nt}: mode 2 f32 differs from unfused"
        );
        assert!(
            same_bits(&r2.q, &r0.q),
            "nt={nt}: mode 2 q differs from unfused"
        );
        assert!(
            same_bits(&r2.k, &r0.k),
            "nt={nt}: mode 2 k differs from unfused"
        );
        assert!(
            same_bits(&r2.v, &r0.v),
            "nt={nt}: mode 2 v differs from unfused"
        );
    }

    match saved_panel {
        Some(v) => std::env::set_var("MINFER_MMQ_Q80_PANEL", v),
        None => std::env::remove_var("MINFER_MMQ_Q80_PANEL"),
    }
}

struct SwigluRun {
    mid: Vec<f32>,
    o5: Vec<f32>,
    o8: Vec<f32>,
    prepass: u64,
    fused: u64,
    raw_legacy: u64,
    q80_panel: u64,
}

fn build_swiglu_exec_group(
    cb: &mut CudaBackend,
    tag: &str,
    d: usize,
    nt: usize,
) -> (ComputeGraph, [NodeId; 3]) {
    let w5 = register_quant_weight(cb, &format!("{tag}_w5"), d, 128, TensorType::Q5_0);
    let w8 = register_quant_weight(cb, &format!("{tag}_w8"), d, 128, TensorType::Q8_0);
    let mut b = GraphBuilder::new();
    let gate = b.input("gate", [d, nt, 1, 1], DType::F32);
    let up = b.input("up", [d, nt, 1, 1], DType::F32);
    let sw = b.swiglu(gate, up);
    let o5 = b.matmul(sw, &w5, None);
    let o8 = b.matmul(sw, &w8, None);
    b.output(o5);
    b.output(o8);
    let mut g = b.build();
    cuda_nodes(&mut g, &[sw, o5, o8]);
    (g, [sw, o5, o8])
}

fn run_swiglu(
    cb: &mut CudaBackend,
    cfg: EngineConfig,
    g: &ComputeGraph,
    ids: &[NodeId; 3],
    gate: usize,
    up: usize,
    mid: usize,
    o5: usize,
    o8: usize,
    mid_init: &[f32],
) -> SwigluRun {
    cb.write_host(mid, mid_init).unwrap();
    cb.state.clear_mmq_cache();
    crate::testfail::reset_checked();
    crate::config::with_config(cfg, || {
        cb.exec_ids(&g.nodes[ids[0]], &[gate, up], mid, None)?;
        cb.exec_ids(&g.nodes[ids[1]], &[mid], o5, None)?;
        cb.exec_ids(&g.nodes[ids[2]], &[mid], o8, None)?;
        Ok::<(), String>(())
    })
    .unwrap();
    cb.synchronize();
    SwigluRun {
        mid: cb.copy_to_host(mid).unwrap(),
        o5: cb.copy_to_host(o5).unwrap(),
        o8: cb.copy_to_host(o8).unwrap(),
        prepass: crate::testfail::checked("cuda_mmq_a_prepass_transposed"),
        fused: crate::testfail::checked("cuda_mmq_a_fuse_swiglu"),
        raw_legacy: crate::testfail::checked("cuda_mmq_raw_nb_bt_legacy"),
        q80_panel: crate::testfail::checked("cuda_mmq_q80_panel"),
    }
}

#[test]
fn mixed_swiglu_producer_is_mode1_and_matches_unfused() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let saved_panel = std::env::var_os("MINFER_MMQ_Q80_PANEL");
    std::env::set_var("MINFER_MMQ_Q80_PANEL", "1");
    let cfg = mixed_base_cfg();
    let mut cfg0 = cfg.clone();
    cfg0.mmq_a_fuse = 0;
    let mut cfg1 = cfg.clone();
    cfg1.mmq_a_fuse = 1;
    let mut cfg2 = cfg.clone();
    cfg2.mmq_a_fuse = 2;
    let d = 896usize;
    let nt = 16usize;
    let (g, ids) = build_swiglu_exec_group(&mut cb, "mixed_swiglu_exec", d, nt);
    map_with(&mut cb, &g, &cfg1);
    let sw = ids[0];
    assert!(cb.fused_a_ok(sw), "SwiGLU mixed producer must be fused");
    assert!(!cb.fused_a_kquant_skip_ok(sw));
    assert!(!cb.fused_a_q80_ok(sw));

    let gate = cb.alloc_buffer(d * nt);
    let up = cb.alloc_buffer(d * nt);
    let mid = cb.alloc_buffer(d * nt);
    let o5 = cb.alloc_buffer(128 * nt);
    let o8 = cb.alloc_buffer(128 * nt);
    let gs: Vec<f32> = (0..d * nt)
        .map(|i| ((i * 13) % 23) as f32 / 5.0 - 2.1)
        .collect();
    let us: Vec<f32> = (0..d * nt)
        .map(|i| ((i * 7) % 17) as f32 / 6.0 - 1.2)
        .collect();
    cb.write_host(gate, &gs).unwrap();
    cb.write_host(up, &us).unwrap();
    let e = sentinel(d * nt);

    let r0 = run_swiglu(&mut cb, cfg0, &g, &ids, gate, up, mid, o5, o8, &e);
    assert!(!same_bits(&r0.mid, &e), "unfused SwiGLU writes f32");
    assert_eq!(r0.prepass, 1, "unfused SwiGLU group shares one prepass");
    assert_eq!(r0.fused, 0, "mode 0 must not run the fused SwiGLU producer");
    assert_eq!(r0.raw_legacy, 1);
    assert_eq!(r0.q80_panel, 1);

    let r1 = run_swiglu(&mut cb, cfg1, &g, &ids, gate, up, mid, o5, o8, &e);
    assert!(
        !same_bits(&r1.mid, &e),
        "mode 1 writes the f32 producer output"
    );
    assert_eq!(r1.prepass, 0, "mode 1 must remove the standalone prepass");
    assert_eq!(r1.fused, 1, "mode 1 must run the fused SwiGLU producer");
    assert_eq!(r1.raw_legacy, 1);
    assert_eq!(r1.q80_panel, 1);
    assert!(same_bits(&r1.mid, &r0.mid), "fused SwiGLU f32 differs");
    assert!(same_bits(&r1.o5, &r0.o5), "legacy Q5_0 consumer differs");
    assert!(same_bits(&r1.o8, &r0.o8), "Q8_0 consumer differs");

    let _nbt = NbBtGuard::mode2();
    assert_eq!(
        crate::config::with_config(cfg2.clone(), || cb.state.mmq_a_fuse_mode()),
        2,
        "SwiGLU forced mode-2 setup must actually select mode 2"
    );
    let r2 = run_swiglu(&mut cb, cfg2, &g, &ids, gate, up, mid, o5, o8, &e);
    drop(_nbt);
    assert!(
        !same_bits(&r2.mid, &e),
        "forced mode 2 writes the mixed SwiGLU f32 output"
    );
    assert_eq!(r2.prepass, 0, "forced mode 2 elides the standalone prepass");
    assert_eq!(r2.fused, 1, "forced mode 2 stays on the mode-1 producer");
    assert_eq!(r2.raw_legacy, 1);
    assert_eq!(r2.q80_panel, 1);
    assert!(same_bits(&r2.mid, &r0.mid));
    assert!(same_bits(&r2.o5, &r0.o5));
    assert!(same_bits(&r2.o8, &r0.o8));

    match saved_panel {
        Some(v) => std::env::set_var("MINFER_MMQ_Q80_PANEL", v),
        None => std::env::remove_var("MINFER_MMQ_Q80_PANEL"),
    }
}
