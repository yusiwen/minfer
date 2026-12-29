//! #1081/#1084: K-quant/legacy attention-output pad40_t fusion — strict consumer
//! window, mode-1/mode-2 dispatch, tail mode-1-only behavior, and bit-identity
//! against the unfused attention + standalone `quantize_q8_0_pad40_t` path.

use super::*;
use crate::config::EngineConfig;
use crate::graph::kvformat::KvFormat;
use crate::graph::ops::{AttnMeta, AttnMode};
use crate::graph::ComputeGraph;
use crate::quantize::QuantTarget;

fn pad40_base_cfg() -> EngineConfig {
    let mut cfg = crate::config::get().clone();
    cfg.mmq = true;
    cfg.mmq_raw = true;
    cfg.mmq_raw_nb = true;
    cfg.mmq_a_transpose = true;
    cfg.mmq_q6k_nb = true;
    cfg.mmq_q5k_nb = true;
    cfg.mmq_legacy_nb = true;
    cfg.mmq_a_fuse = 2;
    cfg.mmq_raw_kd = 8;
    cfg.no_prefill_gemm = false;
    cfg.graph_dump = None;
    cfg.dump_dir = None;
    cfg
}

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

fn mark_cuda(g: &mut ComputeGraph, ids: &[NodeId]) {
    for &id in ids {
        g.nodes[id].backend = Some(crate::graph::Backend::CUDA);
    }
}

fn norm_tensor(name: &str, ttype: TensorType, id: usize, od: usize) -> Tensor {
    let mut t = Tensor::new(ttype, &[id as i64, od as i64, 1, 1]);
    t.name = name.to_string();
    t
}

fn register_quant_weight(cb: &CudaBackend, name: &str, id: usize, od: usize, ttype: TensorType) {
    let target = match ttype {
        TensorType::Q4_K => QuantTarget::Q4_K,
        TensorType::Q5_K => QuantTarget::Q5_K,
        TensorType::Q4_0 => QuantTarget::Q4_0,
        TensorType::Q4_1 => QuantTarget::Q4_1,
        TensorType::Q5_0 => QuantTarget::Q5_0,
        TensorType::Q5_1 => QuantTarget::Q5_1,
        other => panic!("pad40_attn: unsupported test weight {other:?}"),
    };
    let mut raw = Vec::new();
    for r in 0..od {
        let row: Vec<f32> = (0..id)
            .map(|i| (((r * 131 + i * 37) % 23) as f32 - 11.0) / 9.0)
            .collect();
        raw.extend_from_slice(&crate::quantize::quantize_row(target, &row));
    }
    cb.state.register_weight(name, &raw);
}

fn register_raw_weight(cb: &CudaBackend, name: &str, id: usize, od: usize, ttype: TensorType) {
    let per_row = if matches!(
        ttype,
        TensorType::Q4_0 | TensorType::Q4_1 | TensorType::Q5_0 | TensorType::Q5_1
    ) {
        id / 32
    } else {
        id / 256
    };
    let block = match ttype {
        TensorType::Q4_0 => 18,
        TensorType::Q4_1 => 20,
        TensorType::Q5_0 => 22,
        TensorType::Q5_1 => 24,
        TensorType::Q4_K => 144,
        TensorType::Q5_K => 176,
        TensorType::Q6_K => 210,
        TensorType::Q8_0 => 34,
        other => panic!("pad40_attn: unsupported test weight {other:?}"),
    };
    let raw = vec![0u8; od * per_row * block];
    cb.state.register_weight(name, &raw);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapShape {
    Good,
    Q80Consumer,
    CpuConsumer,
    Interleaved,
    ProducerOutput,
    DimMismatch,
    Legacy,
}

const NH: usize = 4;
const NK: usize = 2;
const HD: usize = 128;
const NT: usize = 130;
const N_CTX: usize = 256;
const DIM: usize = NH * HD;
const NKT: usize = NK * HD;
const OD: usize = 32;
/// #1084: Qwen2.5-0.5B attention geometry — hidden = n_head*hd = 896
/// (nchunk 28, nchunk_pad 32, four padded tail chunks).
const TAIL_NH: usize = 14;
const TAIL_NK: usize = 2;
const TAIL_HD: usize = 64;
const TAIL_DIM: usize = TAIL_NH * TAIL_HD;
const TAIL_NKT: usize = TAIL_NK * TAIL_HD;

fn build_attn_graph(
    cb: &CudaBackend,
    shape: MapShape,
    tag: &str,
) -> (ComputeGraph, NodeId, NodeId, Option<NodeId>) {
    let (wt, wid) = match shape {
        MapShape::Good
        | MapShape::CpuConsumer
        | MapShape::Interleaved
        | MapShape::ProducerOutput => (TensorType::Q4_K, DIM),
        MapShape::Q80Consumer => (TensorType::Q8_0, DIM),
        MapShape::DimMismatch => (TensorType::Q4_K, 256),
        MapShape::Legacy => (TensorType::Q4_0, DIM),
    };
    let wname = format!("pad40_attn_w_{tag}");
    register_raw_weight(cb, &wname, wid, OD, wt);
    let w = norm_tensor(&wname, wt, wid, OD);
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut b = GraphBuilder::new();
    let q = b.input("q", [DIM, NT, 1, 1], DType::F32);
    let k = b.input("k", [NKT, NT, 1, 1], DType::F32);
    let v = b.input("v", [NKT, NT, 1, 1], DType::F32);
    let pp = b.input("positions", [NT, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, N_CTX);
    let load = b.kvcache_load(0, NKT, N_CTX, NK);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: NH,
            n_head_kv: NK,
            hd: HD,
            hd_kv: HD,
            nkt: NKT,
            scale,
        },
    );
    let extra = if shape == MapShape::Interleaved {
        Some(b.add(q, q))
    } else {
        None
    };
    let m = b.matmul(at, &w, None);
    b.output(m);
    if shape == MapShape::ProducerOutput {
        b.output(at);
    }
    let mut g = b.build();
    let mut ids = vec![store, load, at, m];
    if let Some(e) = extra {
        ids.push(e);
    }
    mark_cuda(&mut g, &ids);
    if shape == MapShape::CpuConsumer {
        g.nodes[m].backend = Some(crate::graph::Backend::CPU);
    }
    (g, at, m, extra)
}

#[test]
fn pad40_attention_map_requires_strict_kquant_legacy_window() {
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
    let cfg = pad40_base_cfg();

    for (shape, want) in [
        (MapShape::Good, true),
        (MapShape::Legacy, true),
        (MapShape::Q80Consumer, false),
        (MapShape::CpuConsumer, false),
        (MapShape::Interleaved, false),
        (MapShape::ProducerOutput, false),
        (MapShape::DimMismatch, false),
    ] {
        let (g, at, _, _) = build_attn_graph(&cb, shape, &format!("{shape:?}"));
        crate::config::with_config(cfg.clone(), || cb.set_fused_a_map(&g));
        assert_eq!(
            cb.fused_a_pad40_ok(at),
            want,
            "{shape:?}: pad40 attention map"
        );
        assert_eq!(
            cb.fused_a_pad40_skip_ok(at),
            want,
            "{shape:?}: whole-256 pad40 skip map"
        );
        assert_eq!(
            crate::config::with_config(cfg.clone(), || cb.pad40_producer_mode(at)),
            if want { 2 } else { 0 },
            "{shape:?}: whole-256 effective mode under mode-2 request"
        );
    }

    // Q5_K consumers follow their own raw-NB gate.
    let cfg_q5k_off = {
        let mut c = cfg.clone();
        c.mmq_q5k_nb = false;
        c
    };
    let (g, at, _, _) = build_attn_graph_q5k(&cb);
    crate::config::with_config(cfg.clone(), || cb.set_fused_a_map(&g));
    assert!(cb.fused_a_pad40_ok(at), "Q5_K consumer default gate");
    assert!(
        cb.fused_a_pad40_skip_ok(at),
        "Q5_K whole-256 window stays skip-eligible"
    );
    assert_eq!(
        crate::config::with_config(cfg.clone(), || cb.pad40_producer_mode(at)),
        2,
        "Q5_K whole-256 mode-2 request selects skip"
    );
    crate::config::with_config(cfg_q5k_off, || cb.set_fused_a_map(&g));
    assert!(
        !cb.fused_a_pad40_ok(at),
        "MINFER_MMQ_Q5K_NB=0 must close the pad40 attention map"
    );
    assert!(!cb.fused_a_pad40_skip_ok(at));

    // Legacy consumers follow MINFER_MMQ_LEGACY_NB.
    let cfg_legacy_off = {
        let mut c = cfg.clone();
        c.mmq_legacy_nb = false;
        c
    };
    let (g, at, _, _) = build_attn_graph(&cb, MapShape::Legacy, "legacy_gate");
    crate::config::with_config(cfg_legacy_off, || cb.set_fused_a_map(&g));
    assert!(
        !cb.fused_a_pad40_ok(at),
        "MINFER_MMQ_LEGACY_NB=0 must close the pad40 attention map"
    );
    assert!(!cb.fused_a_pad40_skip_ok(at));

    // kd != 8 has no transposed raw-NB consumer path.
    let cfg_kd4 = {
        let mut c = cfg.clone();
        c.mmq_raw_kd = 4;
        c
    };
    let (g, at, _, _) = build_attn_graph(&cb, MapShape::Good, "kd4_gate");
    crate::config::with_config(cfg_kd4, || cb.set_fused_a_map(&g));
    assert!(!cb.fused_a_pad40_ok(at), "kd=4 must close the pad40 map");
    assert!(!cb.fused_a_pad40_skip_ok(at));
}

/// #1084: tail attention (0.5B hidden 896) is a strictly direct/contiguous
/// legacy-only mode-1 window. It must never enter the skip set, even when the
/// global policy requests mode 2; Q4_K/Q5_K/Q6_K/Q8_0/mixed/ineligible
/// consumers keep ordinary attention + the standalone prepass.
#[test]
fn pad40_tail_attention_map_is_mode1_only_and_strict() {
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
    let cfg = pad40_base_cfg();

    for (shape, label, want) in [
        (TailShape::Good(TensorType::Q4_0), "q4_0", true),
        (TailShape::Good(TensorType::Q4_1), "q4_1", true),
        (TailShape::Good(TensorType::Q5_0), "q5_0", true),
        (TailShape::Good(TensorType::Q5_1), "q5_1", true),
        (TailShape::Good(TensorType::Q4_K), "q4_k", false),
        (TailShape::Good(TensorType::Q5_K), "q5_k", false),
        (TailShape::Good(TensorType::Q6_K), "q6_k", false),
        (TailShape::Good(TensorType::Q8_0), "q8_0", false),
        (TailShape::MixedLegacyQ4K, "mixed_legacy_q4k", false),
        (TailShape::CpuConsumer, "cpu_consumer", false),
        (TailShape::Interleaved, "interleaved", false),
        (TailShape::ProducerOutput, "producer_output", false),
        (TailShape::DimMismatch, "dim_mismatch", false),
        (TailShape::TransposedB, "transposed_b", false),
        (TailShape::Unregistered, "unregistered", false),
        (TailShape::DirectView, "direct_view", false),
    ] {
        let built = build_tail_attn_graph(
            &cb,
            shape,
            &format!("map_{label}"),
            TAIL_NH,
            TAIL_NK,
            TAIL_HD,
            None,
        );
        crate::config::with_config(cfg.clone(), || cb.set_fused_a_map(&built.graph));
        assert_eq!(
            cb.fused_a_pad40_ok(built.at),
            want,
            "{label}: tail pad40 mode-1 map"
        );
        assert!(
            !cb.fused_a_pad40_skip_ok(built.at),
            "{label}: tail must never enter the whole-256 skip set"
        );
        assert_eq!(
            crate::config::with_config(cfg.clone(), || cb.pad40_producer_mode(built.at)),
            if want { 1 } else { 0 },
            "{label}: tail effective mode under forced mode-2 request"
        );
    }

    // The other supported tail geometry (hd 128, seven heads) takes the same
    // legacy mode-1 window and is likewise excluded from skip.
    let hd128 = build_tail_attn_graph(
        &cb,
        TailShape::Good(TensorType::Q4_0),
        "map_hd128_tail",
        7,
        1,
        128,
        None,
    );
    crate::config::with_config(cfg.clone(), || cb.set_fused_a_map(&hd128.graph));
    assert!(cb.fused_a_pad40_ok(hd128.at), "hd-128 896 tail map");
    assert!(
        !cb.fused_a_pad40_skip_ok(hd128.at),
        "hd-128 896 tail must stay out of skip"
    );
    assert_eq!(
        crate::config::with_config(cfg.clone(), || cb.pad40_producer_mode(hd128.at)),
        1
    );

    // Every legacy raw-NB gate closes the tail window; kd != 8 does too.
    let tail = build_tail_attn_graph(
        &cb,
        TailShape::Good(TensorType::Q4_0),
        "map_gates",
        TAIL_NH,
        TAIL_NK,
        TAIL_HD,
        None,
    );
    let mut gates = Vec::new();
    let mut c = cfg.clone();
    c.mmq_legacy_nb = false;
    gates.push((c, "MINFER_MMQ_LEGACY_NB=0"));
    let mut c = cfg.clone();
    c.mmq_raw = false;
    gates.push((c, "MINFER_MMQ_RAW=0"));
    let mut c = cfg.clone();
    c.mmq_raw_nb = false;
    gates.push((c, "MINFER_MMQ_RAW_NB=0"));
    let mut c = cfg.clone();
    c.mmq_a_transpose = false;
    gates.push((c, "MINFER_MMQ_A_TRANSPOSE=0"));
    let mut c = cfg.clone();
    c.mmq_raw_kd = 4;
    gates.push((c, "MINFER_MMQ_RAW_KD=4"));
    for (c, label) in gates {
        crate::config::with_config(c, || cb.set_fused_a_map(&tail.graph));
        assert!(
            !cb.fused_a_pad40_ok(tail.at),
            "{label} must close the tail pad40 map"
        );
        assert!(!cb.fused_a_pad40_skip_ok(tail.at));
    }

    // Policy modes: tail is fused in explicit mode 1, unfused in mode 0, and
    // still mode 1 when mode 2 is requested.
    let mut mode1 = cfg.clone();
    mode1.mmq_a_fuse = 1;
    crate::config::with_config(mode1.clone(), || cb.set_fused_a_map(&tail.graph));
    assert!(cb.fused_a_pad40_ok(tail.at));
    assert_eq!(
        crate::config::with_config(mode1, || cb.pad40_producer_mode(tail.at)),
        1
    );
    let mut mode0 = cfg.clone();
    mode0.mmq_a_fuse = 0;
    crate::config::with_config(mode0.clone(), || cb.set_fused_a_map(&tail.graph));
    assert_eq!(
        crate::config::with_config(mode0, || cb.pad40_producer_mode(tail.at)),
        0,
        "mode 0 must leave the tail attention producer unfused"
    );
}

fn build_attn_graph_q5k(cb: &CudaBackend) -> (ComputeGraph, NodeId, NodeId, Option<NodeId>) {
    let wname = "pad40_attn_w_q5k";
    register_raw_weight(cb, wname, DIM, OD, TensorType::Q5_K);
    let w = norm_tensor(wname, TensorType::Q5_K, DIM, OD);
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut b = GraphBuilder::new();
    let q = b.input("q", [DIM, NT, 1, 1], DType::F32);
    let k = b.input("k", [NKT, NT, 1, 1], DType::F32);
    let v = b.input("v", [NKT, NT, 1, 1], DType::F32);
    let pp = b.input("positions", [NT, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, N_CTX);
    let load = b.kvcache_load(0, NKT, N_CTX, NK);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: NH,
            n_head_kv: NK,
            hd: HD,
            hd_kv: HD,
            nkt: NKT,
            scale,
        },
    );
    let m = b.matmul(at, &w, None);
    b.output(m);
    let mut g = b.build();
    mark_cuda(&mut g, &[store, load, at, m]);
    (g, at, m, None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailShape {
    Good(TensorType),
    MixedLegacyQ4K,
    CpuConsumer,
    Interleaved,
    ProducerOutput,
    DimMismatch,
    TransposedB,
    Unregistered,
    DirectView,
}

struct TailGraph {
    graph: ComputeGraph,
    at: NodeId,
    m: NodeId,
    store: NodeId,
}

/// #1084: build a tail-width attention graph for map and execution tests.
/// `nh`/`nk`/`hd` are explicit so the official 0.5B geometry (14, 2, 64 ->
/// dim 896) and the hd-128 tail geometry (7, 1, 128 -> dim 896) share one path.
fn build_tail_attn_graph(
    cb: &CudaBackend,
    shape: TailShape,
    tag: &str,
    nh: usize,
    nk: usize,
    hd: usize,
    kv_format: Option<KvFormat>,
) -> TailGraph {
    let dim = nh * hd;
    let nkt = nk * hd;
    let (wt, wid) = match shape {
        TailShape::Good(t) => (t, dim),
        TailShape::MixedLegacyQ4K
        | TailShape::CpuConsumer
        | TailShape::Interleaved
        | TailShape::ProducerOutput
        | TailShape::TransposedB
        | TailShape::Unregistered
        | TailShape::DirectView => (TensorType::Q4_0, dim),
        TailShape::DimMismatch => (TensorType::Q4_0, 512),
    };
    let wname = format!("pad40_tail_w_{tag}");
    if shape != TailShape::Unregistered {
        if matches!(
            wt,
            TensorType::Q4_0 | TensorType::Q4_1 | TensorType::Q5_0 | TensorType::Q5_1
        ) {
            register_quant_weight(cb, &wname, wid, OD, wt);
        } else {
            // Map-only negatives (Q4_K/Q5_K/Q6_K/Q8_0): a raw registered
            // placeholder is enough to prove the legacy-type gate rejects them.
            register_raw_weight(cb, &wname, wid, OD, wt);
        }
    }
    let mixed_w2 = if shape == TailShape::MixedLegacyQ4K {
        let w2name = format!("pad40_tail_w2_{tag}");
        register_raw_weight(cb, &w2name, dim, OD, TensorType::Q4_K);
        Some(norm_tensor(&w2name, TensorType::Q4_K, dim, OD))
    } else {
        None
    };
    let w = norm_tensor(&wname, wt, wid, OD);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut b = GraphBuilder::new();
    if let Some(fmt) = kv_format {
        b.set_kv_format(fmt);
    }
    let q = b.input("q", [dim, NT, 1, 1], DType::F32);
    let k = b.input("k", [nkt, NT, 1, 1], DType::F32);
    let v = b.input("v", [nkt, NT, 1, 1], DType::F32);
    let pp = b.input("positions", [NT, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, N_CTX);
    let load = b.kvcache_load(0, nkt, N_CTX, nk);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    let mut ids = vec![store, load, at];
    let (m, m2) = match shape {
        TailShape::DirectView => {
            let view = b.split_parts(at, &[dim])[0];
            let m = b.matmul(view, &w, None);
            ids.push(view);
            (m, None)
        }
        TailShape::MixedLegacyQ4K => {
            let m1 = b.matmul(at, &w, None);
            let m2 = b.matmul(at, mixed_w2.as_ref().expect("mixed Q4_K weight"), None);
            (m1, Some(m2))
        }
        TailShape::Interleaved => {
            let extra = b.add(q, q);
            let m = b.matmul(at, &w, None);
            ids.push(extra);
            (m, None)
        }
        _ => {
            let m = b.matmul(at, &w, None);
            (m, None)
        }
    };
    b.output(m);
    if let Some(m2) = m2 {
        b.output(m2);
    }
    if shape == TailShape::ProducerOutput {
        b.output(at);
    }
    let mut g = b.build();
    ids.push(m);
    if let Some(m2) = m2 {
        ids.push(m2);
    }
    mark_cuda(&mut g, &ids);
    if shape == TailShape::CpuConsumer {
        g.nodes[m].backend = Some(crate::graph::Backend::CPU);
    }
    if shape == TailShape::TransposedB {
        g.nodes[m].op = crate::graph::ops::Op::MatMul { transpose_b: true };
    }
    TailGraph {
        graph: g,
        at,
        m,
        store,
    }
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// One attention + attn_output MatMul arm over the same graph/inputs.
#[allow(clippy::too_many_arguments)]
fn run_pad40_arm(
    cb: &mut CudaBackend,
    g: &ComputeGraph,
    at: NodeId,
    m: NodeId,
    store: NodeId,
    cfg: EngineConfig,
    q: usize,
    k: usize,
    v: usize,
    pos: usize,
    kreg: usize,
    vreg: usize,
    out: usize,
    mout: usize,
    out_sentinel: &[f32],
    kv_words: usize,
) -> (Vec<f32>, Vec<f32>, u64, u64) {
    cb.write_host(kreg, &vec![0f32; N_CTX * kv_words]).unwrap();
    cb.write_host(vreg, &vec![0f32; N_CTX * kv_words]).unwrap();
    cb.exec_ids(&g.nodes[store], &[k, v, pos], kreg, Some((kreg, vreg)))
        .unwrap();
    cb.write_host(out, out_sentinel).unwrap();
    cb.write_host(mout, &vec![0f32; OD * NT]).unwrap();
    crate::testfail::reset_checked();
    crate::config::with_config(cfg, || {
        cb.exec_ids(&g.nodes[at], &[q, kreg, pos], out, Some((kreg, vreg)))
            .unwrap();
        cb.exec_ids(&g.nodes[m], &[out], mout, None).unwrap();
    });
    cb.synchronize();
    (
        cb.copy_to_host(out).unwrap(),
        cb.copy_to_host(mout).unwrap(),
        crate::testfail::checked("cuda_attn_pad40_fused"),
        crate::testfail::checked("cuda_attn_pad40_skip"),
    )
}

#[test]
fn pad40_attention_arms_match_unfused_and_skip_only_in_mode2() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let smem_limit = cb.state.optin_smem_limit();
    if smem_limit < crate::cuda::FA_PREFILL_HD128_SMEM_NEED {
        eprintln!(
            "skipping: hd-128 FA prefill needs {} B opt-in shared memory, device has {smem_limit} B",
            crate::cuda::FA_PREFILL_HD128_SMEM_NEED
        );
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _nbt = NbBtGuard::mode2();
    cb.set_kv_f16_for_test(true);
    let base = pad40_base_cfg();
    let sentinel = vec![f32::from_bits(0x5A5A_5A5A); DIM * NT];
    let qs: Vec<f32> = (0..DIM * NT)
        .map(|i| (((i * 37) % 19) as f32) / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..NKT * NT)
        .map(|i| (((i * 41) % 13) as f32) / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..NKT * NT)
        .map(|i| (((i * 57) % 11) as f32) / 3.0 - 1.8)
        .collect();
    let pos: Vec<f32> = (0..NT).map(|p| f32::from_bits(p as u32)).collect();

    for (wtype, tag) in [
        (TensorType::Q5_K, "q5k"),
        (TensorType::Q4_K, "q4k"),
        (TensorType::Q4_0, "q4_0"),
    ] {
        let wname = format!("pad40_attn_run_{tag}");
        register_quant_weight(&cb, &wname, DIM, OD, wtype);
        let w = norm_tensor(&wname, wtype, DIM, OD);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let mut b = GraphBuilder::new();
        let q = b.input("q", [DIM, NT, 1, 1], DType::F32);
        let k = b.input("k", [NKT, NT, 1, 1], DType::F32);
        let v = b.input("v", [NKT, NT, 1, 1], DType::F32);
        let pp = b.input("positions", [NT, 1, 1, 1], DType::I32);
        let store = b.kvcache_store(0, k, v, N_CTX);
        let load = b.kvcache_load(0, NKT, N_CTX, NK);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: NH,
                n_head_kv: NK,
                hd: HD,
                hd_kv: HD,
                nkt: NKT,
                scale,
            },
        );
        let m = b.matmul(at, &w, None);
        b.output(m);
        let mut g = b.build();
        mark_cuda(&mut g, &[store, load, at, m]);
        crate::config::with_config(base.clone(), || cb.set_fused_a_map(&g));
        assert!(
            cb.fused_a_pad40_ok(at),
            "{tag}: strict K-quant/legacy attention window"
        );

        let qb = cb.alloc_buffer(DIM * NT);
        let kb = cb.alloc_buffer(NKT * NT);
        let vb = cb.alloc_buffer(NKT * NT);
        let pb = cb.alloc_buffer(NT);
        let out = cb.alloc_buffer(DIM * NT);
        let mout = cb.alloc_buffer(OD * NT);
        let kreg = cb.alloc_buffer(NKT * N_CTX);
        let vreg = cb.alloc_buffer(NKT * N_CTX);
        cb.write_host(qb, &qs).unwrap();
        cb.write_host(kb, &ks).unwrap();
        cb.write_host(vb, &vs).unwrap();
        cb.write_host(pb, &pos).unwrap();
        cb.write_host(kreg, &vec![0f32; NKT * N_CTX]).unwrap();
        cb.write_host(vreg, &vec![0f32; NKT * N_CTX]).unwrap();

        let mut mode0 = base.clone();
        mode0.mmq_a_fuse = 0;
        let (out0, m0, fused0, skip0) = run_pad40_arm(
            &mut cb, &g, at, m, store, mode0, qb, kb, vb, pb, kreg, vreg, out, mout, &sentinel, NKT,
        );
        assert_eq!((fused0, skip0), (0, 0), "{tag}: mode 0 is unfused");
        assert!(
            !same_bits(&out0, &sentinel),
            "{tag}: mode 0 writes f32 output"
        );

        let mut mode1 = base.clone();
        mode1.mmq_a_fuse = 1;
        let (out1, m1, fused1, skip1) = run_pad40_arm(
            &mut cb, &g, at, m, store, mode1, qb, kb, vb, pb, kreg, vreg, out, mout, &sentinel, NKT,
        );
        assert!(fused1 > 0, "{tag}: mode 1 must fuse pad40 attention");
        assert_eq!(skip1, 0, "{tag}: mode 1 must keep the f32 output");
        assert!(!same_bits(&out1, &sentinel));
        assert!(
            same_bits(&m1, &m0),
            "{tag}: mode 1 MatMul output bit-identity"
        );
        assert!(
            same_bits(&out1, &out0),
            "{tag}: mode 1 f32 output bit-identity"
        );

        let mut mode2 = base.clone();
        mode2.mmq_a_fuse = 2;
        let (out2, m2, fused2, skip2) = run_pad40_arm(
            &mut cb,
            &g,
            at,
            m,
            store,
            mode2.clone(),
            qb,
            kb,
            vb,
            pb,
            kreg,
            vreg,
            out,
            mout,
            &sentinel,
            NKT,
        );
        assert!(fused2 > 0, "{tag}: mode 2 must fuse pad40 attention");
        assert!(skip2 > 0, "{tag}: mode 2 must skip the f32 output");
        assert!(
            same_bits(&out2, &sentinel),
            "{tag}: mode 2 leaves the attention f32 output untouched"
        );
        assert!(
            same_bits(&m2, &m0),
            "{tag}: mode 2 MatMul output bit-identity (cache hit)"
        );

        // Advisory skip ladder: arm the hd-128 f16 pad40 skip launch to fail;
        // the launcher must fall back to the mode-1 kernel (f32 written,
        // cache dead_write false) and still produce the same MatMul output.
        {
            let _arm =
                crate::testfail::InjectionGuard::arm("launch:fa_prefill_kv__f16_causal_pad40_skip");
            let (out3, m3, fused3, skip3) = run_pad40_arm(
                &mut cb,
                &g,
                at,
                m,
                store,
                mode2.clone(),
                qb,
                kb,
                vb,
                pb,
                kreg,
                vreg,
                out,
                mout,
                &sentinel,
                NKT,
            );
            assert!(fused3 > 0, "{tag}: skip-failure must fall back to mode 1");
            assert_eq!(
                skip3, 0,
                "{tag}: mode-1 fallback must not skip the f32 write"
            );
            assert!(
                !same_bits(&out3, &sentinel),
                "{tag}: mode-1 fallback writes the attention f32 output"
            );
            assert!(
                same_bits(&m3, &m0),
                "{tag}: mode-1 fallback MatMul output bit-identity"
            );
        }
    }
}

/// #1081: the packed q8_0 KV route (once-per-layer f16 staging at nt=130) must
/// also fuse the pad40 attention plane and skip the f32 output under mode 2,
/// with the following MatMul hitting the cache and matching the unfused arm.
#[test]
fn pad40_attention_packed_q8_0_kv_staged_skip_matches_unfused() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let smem_limit = cb.state.optin_smem_limit();
    if smem_limit < crate::cuda::FA_PREFILL_HD128_SMEM_NEED {
        eprintln!(
            "skipping: hd-128 FA prefill needs {} B opt-in shared memory, device has {smem_limit} B",
            crate::cuda::FA_PREFILL_HD128_SMEM_NEED
        );
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _nbt = NbBtGuard::mode2();
    cb.set_kv_q8_for_test();
    let base = pad40_base_cfg();
    let wname = "pad40_attn_run_q8kv";
    register_quant_weight(&cb, wname, DIM, OD, TensorType::Q4_0);
    let w = norm_tensor(wname, TensorType::Q4_0, DIM, OD);
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut b = GraphBuilder::new();
    b.set_kv_format(KvFormat::Q8_0);
    let q = b.input("q", [DIM, NT, 1, 1], DType::F32);
    let k = b.input("k", [NKT, NT, 1, 1], DType::F32);
    let v = b.input("v", [NKT, NT, 1, 1], DType::F32);
    let pp = b.input("positions", [NT, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, N_CTX);
    let load = b.kvcache_load(0, NKT, N_CTX, NK);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: NH,
            n_head_kv: NK,
            hd: HD,
            hd_kv: HD,
            nkt: NKT,
            scale,
        },
    );
    let m = b.matmul(at, &w, None);
    b.output(m);
    let mut g = b.build();
    mark_cuda(&mut g, &[store, load, at, m]);
    crate::config::with_config(base.clone(), || cb.set_fused_a_map(&g));
    assert!(cb.fused_a_pad40_ok(at));

    let qs: Vec<f32> = (0..DIM * NT)
        .map(|i| (((i * 37) % 19) as f32) / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..NKT * NT)
        .map(|i| (((i * 41) % 13) as f32) / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..NKT * NT)
        .map(|i| (((i * 57) % 11) as f32) / 3.0 - 1.8)
        .collect();
    let pos: Vec<f32> = (0..NT).map(|p| f32::from_bits(p as u32)).collect();
    let sentinel = vec![f32::from_bits(0x5A5A_5A5A); DIM * NT];
    let kv_words = KvFormat::Q8_0.row_elems(NKT);
    let qb = cb.alloc_buffer(DIM * NT);
    let kb = cb.alloc_buffer(NKT * NT);
    let vb = cb.alloc_buffer(NKT * NT);
    let pb = cb.alloc_buffer(NT);
    let out = cb.alloc_buffer(DIM * NT);
    let mout = cb.alloc_buffer(OD * NT);
    let kreg = cb.alloc_buffer(N_CTX * kv_words);
    let vreg = cb.alloc_buffer(N_CTX * kv_words);
    cb.write_host(qb, &qs).unwrap();
    cb.write_host(kb, &ks).unwrap();
    cb.write_host(vb, &vs).unwrap();
    cb.write_host(pb, &pos).unwrap();

    let mut mode0 = base.clone();
    mode0.mmq_a_fuse = 0;
    let (out0, m0, fused0, skip0) = run_pad40_arm(
        &mut cb, &g, at, m, store, mode0, qb, kb, vb, pb, kreg, vreg, out, mout, &sentinel,
        kv_words,
    );
    assert_eq!((fused0, skip0), (0, 0));
    assert!(!same_bits(&out0, &sentinel));

    let mut mode2 = base;
    mode2.mmq_a_fuse = 2;
    let (out2, m2, fused2, skip2) = run_pad40_arm(
        &mut cb, &g, at, m, store, mode2, qb, kb, vb, pb, kreg, vreg, out, mout, &sentinel,
        kv_words,
    );
    assert!(fused2 > 0, "packed KV: pad40 fusion must run");
    assert!(skip2 > 0, "packed KV: mode 2 must skip f32 output");
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged") > 0,
        "packed KV at nt=130 must take the once-per-layer f16 staging route"
    );
    assert!(same_bits(&out2, &sentinel));
    assert!(same_bits(&m2, &m0), "packed KV: MatMul output bit-identity");
}

/// #1084: a tail attention producer (0.5B hidden 896) is fused in mode 1, but
/// a global mode-2 request (forced here with `NbBtGuard::mode2`) must still
/// execute it as mode 1: the f32 output is written, `cuda_attn_pad40_skip`
/// never fires, and the f32/MatMul outputs are bit-identical to the unfused
/// and explicit mode-1 arms. Covers all four legacy raw-NB consumer types.
#[test]
fn pad40_tail_attention_forced_mode2_stays_mode1_and_matches_unfused() {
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
    cb.set_kv_f16_for_test(true);
    let base = pad40_base_cfg();
    let sentinel = vec![f32::from_bits(0x5A5A_5A5A); TAIL_DIM * NT];
    let qs: Vec<f32> = (0..TAIL_DIM * NT)
        .map(|i| (((i * 37) % 19) as f32) / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..TAIL_NKT * NT)
        .map(|i| (((i * 41) % 13) as f32) / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..TAIL_NKT * NT)
        .map(|i| (((i * 57) % 11) as f32) / 3.0 - 1.8)
        .collect();
    let pos: Vec<f32> = (0..NT).map(|p| f32::from_bits(p as u32)).collect();

    let qb = cb.alloc_buffer(TAIL_DIM * NT);
    let kb = cb.alloc_buffer(TAIL_NKT * NT);
    let vb = cb.alloc_buffer(TAIL_NKT * NT);
    let pb = cb.alloc_buffer(NT);
    let out = cb.alloc_buffer(TAIL_DIM * NT);
    let mout = cb.alloc_buffer(OD * NT);
    let kreg = cb.alloc_buffer(N_CTX * TAIL_NKT);
    let vreg = cb.alloc_buffer(N_CTX * TAIL_NKT);
    cb.write_host(qb, &qs).unwrap();
    cb.write_host(kb, &ks).unwrap();
    cb.write_host(vb, &vs).unwrap();
    cb.write_host(pb, &pos).unwrap();

    for wtype in [
        TensorType::Q4_0,
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
    ] {
        let tag = format!("exec_{wtype:?}");
        let built = build_tail_attn_graph(
            &cb,
            TailShape::Good(wtype),
            &tag,
            TAIL_NH,
            TAIL_NK,
            TAIL_HD,
            None,
        );
        crate::config::with_config(base.clone(), || cb.set_fused_a_map(&built.graph));
        assert!(
            cb.fused_a_pad40_ok(built.at),
            "{wtype:?}: tail 896 attention enters the mode-1 map"
        );
        assert!(
            !cb.fused_a_pad40_skip_ok(built.at),
            "{wtype:?}: tail 896 must not enter the skip map"
        );
        assert_eq!(
            crate::config::with_config(base.clone(), || cb.state.mmq_a_fuse_mode()),
            2,
            "{wtype:?}: test forces global mode 2"
        );
        assert_eq!(
            crate::config::with_config(base.clone(), || cb.pad40_producer_mode(built.at)),
            1,
            "{wtype:?}: tail effective mode degrades to 1 under mode-2 request"
        );

        let mut mode0 = base.clone();
        mode0.mmq_a_fuse = 0;
        let (out0, m0, fused0, skip0) = run_pad40_arm(
            &mut cb,
            &built.graph,
            built.at,
            built.m,
            built.store,
            mode0,
            qb,
            kb,
            vb,
            pb,
            kreg,
            vreg,
            out,
            mout,
            &sentinel,
            TAIL_NKT,
        );
        assert_eq!((fused0, skip0), (0, 0), "{wtype:?}: mode 0 is unfused");
        assert!(
            !same_bits(&out0, &sentinel),
            "{wtype:?}: mode 0 writes the attention f32 output"
        );

        let mut mode1 = base.clone();
        mode1.mmq_a_fuse = 1;
        let (out1, m1, fused1, skip1) = run_pad40_arm(
            &mut cb,
            &built.graph,
            built.at,
            built.m,
            built.store,
            mode1,
            qb,
            kb,
            vb,
            pb,
            kreg,
            vreg,
            out,
            mout,
            &sentinel,
            TAIL_NKT,
        );
        assert!(fused1 > 0, "{wtype:?}: tail mode 1 must fuse pad40");
        assert_eq!(skip1, 0, "{wtype:?}: tail mode 1 must keep f32 output");
        assert!(
            !same_bits(&out1, &sentinel),
            "{wtype:?}: tail mode 1 writes the f32 output"
        );
        assert!(
            same_bits(&out1, &out0),
            "{wtype:?}: tail mode 1 f32 output bit-identity"
        );
        assert!(
            same_bits(&m1, &m0),
            "{wtype:?}: tail mode 1 MatMul output bit-identity"
        );

        // Forced mode-2 request: the tail node must still take mode 1.
        let (out2, m2, fused2, skip2) = run_pad40_arm(
            &mut cb,
            &built.graph,
            built.at,
            built.m,
            built.store,
            base.clone(),
            qb,
            kb,
            vb,
            pb,
            kreg,
            vreg,
            out,
            mout,
            &sentinel,
            TAIL_NKT,
        );
        assert!(
            fused2 > 0,
            "{wtype:?}: tail under mode-2 request must still fuse"
        );
        assert_eq!(
            skip2, 0,
            "{wtype:?}: tail must never reach the skip-write kernel"
        );
        assert!(
            !same_bits(&out2, &sentinel),
            "{wtype:?}: tail under mode-2 request must write its f32 output"
        );
        assert!(
            same_bits(&out2, &out0),
            "{wtype:?}: tail mode-2-request f32 output bit-identity"
        );
        assert!(
            same_bits(&m2, &m0),
            "{wtype:?}: tail mode-2-request MatMul output bit-identity"
        );
        assert!(
            crate::testfail::checked("cuda_mmq_raw_nb_bt_legacy") > 0,
            "{wtype:?}: tail consumer must run the legacy raw-NB kernel"
        );
    }
}

/// #1084: the packed q8_0 KV route must also keep tail attention mode-1 only
/// and bit-identical to the unfused path; at nt=130 it takes the once-per-layer
/// f16 staging route.
#[test]
fn pad40_tail_packed_q8_0_kv_stays_mode1_and_matches_unfused() {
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
    cb.set_kv_q8_for_test();
    let base = pad40_base_cfg();
    let built = build_tail_attn_graph(
        &cb,
        TailShape::Good(TensorType::Q4_0),
        "exec_packed_tail",
        TAIL_NH,
        TAIL_NK,
        TAIL_HD,
        Some(KvFormat::Q8_0),
    );
    crate::config::with_config(base.clone(), || cb.set_fused_a_map(&built.graph));
    assert!(cb.fused_a_pad40_ok(built.at));
    assert!(!cb.fused_a_pad40_skip_ok(built.at));
    assert_eq!(
        crate::config::with_config(base.clone(), || cb.pad40_producer_mode(built.at)),
        1
    );

    let qs: Vec<f32> = (0..TAIL_DIM * NT)
        .map(|i| (((i * 37) % 19) as f32) / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..TAIL_NKT * NT)
        .map(|i| (((i * 41) % 13) as f32) / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..TAIL_NKT * NT)
        .map(|i| (((i * 57) % 11) as f32) / 3.0 - 1.8)
        .collect();
    let pos: Vec<f32> = (0..NT).map(|p| f32::from_bits(p as u32)).collect();
    let sentinel = vec![f32::from_bits(0x5A5A_5A5A); TAIL_DIM * NT];
    let kv_words = KvFormat::Q8_0.row_elems(TAIL_NKT);
    let qb = cb.alloc_buffer(TAIL_DIM * NT);
    let kb = cb.alloc_buffer(TAIL_NKT * NT);
    let vb = cb.alloc_buffer(TAIL_NKT * NT);
    let pb = cb.alloc_buffer(NT);
    let out = cb.alloc_buffer(TAIL_DIM * NT);
    let mout = cb.alloc_buffer(OD * NT);
    let kreg = cb.alloc_buffer(N_CTX * kv_words);
    let vreg = cb.alloc_buffer(N_CTX * kv_words);
    cb.write_host(qb, &qs).unwrap();
    cb.write_host(kb, &ks).unwrap();
    cb.write_host(vb, &vs).unwrap();
    cb.write_host(pb, &pos).unwrap();

    let mut mode0 = base.clone();
    mode0.mmq_a_fuse = 0;
    let (out0, m0, fused0, skip0) = run_pad40_arm(
        &mut cb,
        &built.graph,
        built.at,
        built.m,
        built.store,
        mode0,
        qb,
        kb,
        vb,
        pb,
        kreg,
        vreg,
        out,
        mout,
        &sentinel,
        kv_words,
    );
    assert_eq!((fused0, skip0), (0, 0));
    assert!(!same_bits(&out0, &sentinel));

    let (out2, m2, fused2, skip2) = run_pad40_arm(
        &mut cb,
        &built.graph,
        built.at,
        built.m,
        built.store,
        base,
        qb,
        kb,
        vb,
        pb,
        kreg,
        vreg,
        out,
        mout,
        &sentinel,
        kv_words,
    );
    assert!(fused2 > 0, "packed KV tail: pad40 fusion must run");
    assert_eq!(skip2, 0, "packed KV tail: mode 2 must never skip");
    assert!(
        !same_bits(&out2, &sentinel),
        "packed KV tail: f32 output must be written"
    );
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged") > 0,
        "packed KV tail at nt=130 must take the once-per-layer f16 staging route"
    );
    assert!(
        same_bits(&out2, &out0),
        "packed KV tail: f32 output bit-identity"
    );
    assert!(
        same_bits(&m2, &m0),
        "packed KV tail: MatMul output bit-identity"
    );
}

/// #1185: the decode attention-output pad40 map is a strict direct/contiguous
/// consumer window of CUDA decode-MMVQ MatMuls on `n_head*hd` with whole-warp
/// `hd`; every other shape keeps the unfused chain.
#[test]
fn decode_attn_output_pad40_map_requires_strict_consumer_window() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    let cfg = crate::config::get().clone();

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        GoodQ8,
        GoodQ4K,
        GoodQ50,
        GoodQ5K,
        GoodQ6K,
        GoodQ40,
        F32,
        F16,
        Cpu,
        Interleaved,
        ProducerOutput,
        DimMismatch,
        HdNotWarp,
        Q5KTooSmall,
        Q40TooSmall,
    }
    let build = |case: Case, tag: &str| -> (ComputeGraph, NodeId) {
        let (nh, hd, od, wt): (usize, usize, usize, TensorType) = match case {
            Case::GoodQ8 | Case::Cpu | Case::Interleaved | Case::ProducerOutput => {
                (16, 128, 32, TensorType::Q8_0)
            }
            Case::GoodQ4K | Case::DimMismatch => (16, 128, 32, TensorType::Q4_K),
            Case::GoodQ50 => (16, 128, 32, TensorType::Q5_0),
            Case::GoodQ5K => (16, 128, 64, TensorType::Q5_K),
            Case::GoodQ6K => (16, 128, 64, TensorType::Q6_K),
            Case::GoodQ40 => (16, 128, 32, TensorType::Q4_0),
            Case::F32 => (16, 128, 32, TensorType::F32),
            Case::F16 => (16, 128, 32, TensorType::F16),
            Case::HdNotWarp => (8, 48, 32, TensorType::Q8_0),
            Case::Q5KTooSmall => (16, 128, 16, TensorType::Q5_K),
            Case::Q40TooSmall => (4, 64, 32, TensorType::Q4_0),
        };
        let nkt = 2 * hd;
        let dim = nh * hd;
        let in_dim = if case == Case::DimMismatch {
            dim / 2
        } else {
            dim
        };
        let w = norm_tensor(&format!("dec_attn_w_{tag}"), wt, in_dim, od);
        let mut b = GraphBuilder::new();
        let q = b.input("q", [dim, 1, 1, 1], DType::F32);
        let k = b.input("k", [nkt, 1, 1, 1], DType::F32);
        let v = b.input("v", [nkt, 1, 1, 1], DType::F32);
        let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
        let store = b.kvcache_store(0, k, v, 8);
        let load = b.kvcache_load(0, nkt, 8, 2);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: 2,
                hd,
                hd_kv: hd,
                nkt,
                scale: (hd as f32).sqrt().recip(),
            },
        );
        let m = if case == Case::Interleaved {
            let e = b.add(at, at);
            b.matmul(e, &w, None)
        } else {
            b.matmul(at, &w, None)
        };
        b.output(m);
        if case == Case::ProducerOutput {
            b.output(at);
        }
        let mut g = b.build();
        let mut ids = vec![store, load, at, m];
        if case == Case::Interleaved {
            // the Add node created above is an extra source-carrying node; the
            // map walks graph.nodes, so marking it CUDA is not required for the
            // consumer-window test.
            ids.clear();
            ids.extend([store, load, at, m]);
        }
        mark_cuda(&mut g, &ids);
        if case == Case::Cpu {
            g.nodes[m].backend = Some(crate::graph::Backend::CPU);
        }
        (g, at)
    };

    for (case, want) in [
        (Case::GoodQ8, true),
        (Case::GoodQ4K, true),
        (Case::GoodQ50, true),
        (Case::GoodQ5K, true),
        (Case::GoodQ6K, true),
        (Case::GoodQ40, true),
        (Case::F32, false),
        (Case::F16, false),
        (Case::Cpu, false),
        (Case::Interleaved, false),
        (Case::ProducerOutput, false),
        (Case::DimMismatch, false),
        (Case::HdNotWarp, false),
        (Case::Q5KTooSmall, false),
        (Case::Q40TooSmall, false),
    ] {
        let (g, at) = build(case, &format!("{case:?}"));
        crate::config::with_config(cfg.clone(), || cb.set_fused_a_map(&g));
        assert_eq!(
            cb.decode_attn_pad40_ok(at),
            want,
            "{case:?}: decode attention-output pad40 map"
        );
    }

    // Runtime decode-MMVQ opt-outs close the map for their type.
    // Q4_K has no opt-out flag in the dispatch arm (only the tier floor), so
    // the K-quant opt-out is exercised on Q5_K; Q6_K shares it.
    for (case, off) in [
        (Case::GoodQ8, "q80"),
        (Case::GoodQ5K, "kq"),
        (Case::GoodQ6K, "kq"),
        (Case::GoodQ50, "q50"),
        (Case::GoodQ40, "q40"),
    ] {
        let (g, at) = build(case, &format!("{case:?}_off_{off}"));
        let mut c = cfg.clone();
        match off {
            "q80" => c.no_q80_mmvq = true,
            "kq" => c.no_kq_mmvq = true,
            "q50" => c.no_q50_mmvq = true,
            "q40" => c.no_q40_mmvq = true,
            _ => unreachable!(),
        }
        crate::config::with_config(c, || cb.set_fused_a_map(&g));
        assert!(
            !cb.decode_attn_pad40_ok(at),
            "{case:?}: opt-out {off} must close the decode attention-output map"
        );
    }
}
