//! #1081: K-quant/legacy attention-output pad40_t fusion — strict consumer
//! window, mode-1/mode-2 dispatch, and bit-identity against the unfused
//! attention + standalone `quantize_q8_0_pad40_t` path.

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
    crate::config::with_config(cfg_q5k_off, || cb.set_fused_a_map(&g));
    assert!(
        !cb.fused_a_pad40_ok(at),
        "MINFER_MMQ_Q5K_NB=0 must close the pad40 attention map"
    );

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

    // kd != 8 has no transposed raw-NB consumer path.
    let cfg_kd4 = {
        let mut c = cfg.clone();
        c.mmq_raw_kd = 4;
        c
    };
    let (g, at, _, _) = build_attn_graph(&cb, MapShape::Good, "kd4_gate");
    crate::config::with_config(cfg_kd4, || cb.set_fused_a_map(&g));
    assert!(!cb.fused_a_pad40_ok(at), "kd=4 must close the pad40 map");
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
