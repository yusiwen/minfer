//! #1006: q8_0 producer skip-write map, policy, and dispatch safety.
//!
//! The kernel-level sentinel/plane tests live in `cuda::methods::tests`; these
//! gates prove the backend only reaches those kernels when the strict consumer
//! window is direct, contiguous, CUDA-resident, and panel-ready, and that the
//! runtime policy (mode 2, no legacy prefill, no debug/trace/live readers)
//! falls back to the f32-writing mode 1 otherwise. Attention covers f16 and
//! packed q8_0 KV in both the direct and staged routes at hd 64 and 128.

use super::*;
use crate::config::EngineConfig;

fn skip_base_cfg() -> EngineConfig {
    let mut cfg = crate::config::get().clone();
    cfg.mmq = true;
    cfg.mmq_q80_pad48 = true;
    cfg.mmq_a_fuse = 2;
    cfg.no_prefill_gemm = false;
    cfg.graph_dump = None;
    cfg.dump_dir = None;
    cfg
}

fn q8_weight(name: &str, id: usize, od: usize) -> Tensor {
    let mut w = Tensor::new(TensorType::Q8_0, &[id as i64, od as i64, 1, 1]);
    w.name = name.to_string();
    w
}

fn register_q8_weight(cb: &CudaBackend, name: &str, id: usize, od: usize, pad48: bool) {
    let raw = vec![0u8; od * (id / 32) * 34];
    cb.state.register_weight(name, &raw);
    if pad48 {
        cb.state.register_weight_q80_pad48(name, &raw, od, id);
    }
}

fn register_norm_weight(cb: &CudaBackend, name: &str, d: usize) {
    let raw: Vec<u8> = vec![1.0f32; d]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cb.state.register_weight(name, &raw);
}

fn cuda_nodes(g: &mut crate::graph::ComputeGraph, ids: &[NodeId]) {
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

/// #1006: the runtime skip gate is deliberately separate from the K-quant
/// `mmq_a_fuse_mode`; it must stay off for mode 1, legacy prefill, and every
/// f32 reader (graph dump, dump dir, trace; live uses the same helper).
#[test]
fn q80_skip_policy_requires_mode2_and_no_window_readers() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !st.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let saved_panel = std::env::var_os("MINFER_MMQ_Q80_PANEL");
    let saved_trace = std::env::var_os("MINFER_TRACE");
    std::env::set_var("MINFER_MMQ_Q80_PANEL", "1");
    std::env::remove_var("MINFER_TRACE");

    let base = skip_base_cfg();
    assert!(
        crate::config::with_config(base.clone(), || st.mmq_q80_swz_skip_f32_enabled()),
        "default mode-2 window must allow q8 skip-write"
    );

    let mut mode1 = base.clone();
    mode1.mmq_a_fuse = 1;
    assert!(
        !crate::config::with_config(mode1, || st.mmq_q80_swz_skip_f32_enabled()),
        "MINFER_MMQ_A_FUSE=1 must disable skip-write (mode 1 stays fused)"
    );

    let mut mode0 = base.clone();
    mode0.mmq_a_fuse = 0;
    assert!(
        !crate::config::with_config(mode0, || st.mmq_q80_swz_skip_f32_enabled()),
        "mode 0 must disable skip-write"
    );

    let mut legacy = base.clone();
    legacy.no_prefill_gemm = true;
    assert!(
        !crate::config::with_config(legacy, || st.mmq_q80_swz_skip_f32_enabled()),
        "legacy prefill reads the f32 output and must disable skip-write"
    );

    let mut dump = base.clone();
    dump.graph_dump = Some("/tmp/minfer-skip-graph".to_string());
    assert!(
        !crate::config::with_config(dump, || st.mmq_q80_swz_skip_f32_enabled()),
        "MINFER_GRAPH_DUMP reads the f32 node output"
    );

    let mut dump_dir = base.clone();
    dump_dir.dump_dir = Some("/tmp/minfer-skip-dump".to_string());
    assert!(
        !crate::config::with_config(dump_dir, || st.mmq_q80_swz_skip_f32_enabled()),
        "MINFER_DUMP_DIR reads the f32 node output"
    );

    std::env::set_var("MINFER_TRACE", "/tmp/minfer-skip-trace.json");
    assert!(
        !crate::config::with_config(base.clone(), || st.mmq_q80_swz_skip_f32_enabled()),
        "MINFER_TRACE reads the f32 node output"
    );
    #[cfg(feature = "observe")]
    {
        let (tx, _idle) = tokio::sync::broadcast::channel::<String>(16);
        crate::live::init(tx);
        let _client = crate::live::subscribe();
        assert!(crate::live::enabled());
        assert!(
            !crate::config::with_config(base.clone(), || st.mmq_q80_swz_skip_f32_enabled()),
            "an active live SSE client reads the f32 node output"
        );
        crate::live::detach_client();
    }

    match saved_trace {
        Some(v) => std::env::set_var("MINFER_TRACE", v),
        None => std::env::remove_var("MINFER_TRACE"),
    }
    match saved_panel {
        Some(v) => std::env::set_var("MINFER_MMQ_Q80_PANEL", v),
        None => std::env::remove_var("MINFER_MMQ_Q80_PANEL"),
    }
}

/// #1006/#1121: the strict backend map requires every consumer to be a CUDA
/// q8_0 MatMul that is panel-ready (registered pad48 plane, or the raw-panel
/// fallback), and forbids a producer that is itself a graph output (an external
/// f32 reader).
#[test]
fn q80_skip_map_requires_cuda_panel_ready_consumers_and_no_output_reader() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    let d = 256usize;
    let nt = 16usize;
    let od = 32usize;

    // Good case: contiguous q8 consumers, pad48 plane registered, consumers on
    // CUDA, producer not a graph output.
    let name = "skipf32_good_q8";
    register_q8_weight(&cb, name, d, od, true);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(rn, &q8_weight(name, d, od), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m]);
    cb.set_fused_a_map(&g);
    assert!(g.fused_a_is_q80_only(rn));
    assert!(cb.fused_a_q80_ok(rn));
    assert!(
        cb.fused_a_q80_panel_ok(rn),
        "the fully panel-ready CUDA consumer group is the skip window"
    );

    // Missing padded plane: the raw q8 weight takes the raw-panel fallback,
    // which is panel-ready for the skip-write window too (#1121).
    let name = "skipf32_nopanel_q8";
    register_q8_weight(&cb, name, d, od, false);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(rn, &q8_weight(name, d, od), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m]);
    cb.set_fused_a_map(&g);
    assert!(cb.fused_a_q80_ok(rn));
    assert!(
        cb.fused_a_q80_panel_ok(rn),
        "the raw-panel fallback is skip-write ready"
    );

    // Missing weight registration entirely.
    let legacy_name = "skipf32_unregistered_q8";
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(rn, &q8_weight(legacy_name, d, od), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m]);
    cb.set_fused_a_map(&g);
    assert!(!cb.fused_a_q80_panel_ok(rn));

    // Consumer assigned to another backend: the output crosses a backend
    // boundary, so skipping the f32 write is not allowed.
    let name = "skipf32_cpu_q8";
    register_q8_weight(&cb, name, d, od, true);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(rn, &q8_weight(name, d, od), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn]);
    g.nodes[m].backend = Some(crate::graph::Backend::CPU);
    cb.set_fused_a_map(&g);
    assert!(cb.fused_a_q80_ok(rn));
    assert!(!cb.fused_a_q80_panel_ok(rn));

    // Producer itself is a graph output: an external reader of the f32 buffer.
    let name = "skipf32_output_q8";
    register_q8_weight(&cb, name, d, od, true);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(rn, &q8_weight(name, d, od), None);
    b.output(rn);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m]);
    cb.set_fused_a_map(&g);
    assert!(g.fused_a_is_q80_only(rn));
    assert!(
        !cb.fused_a_q80_panel_ok(rn),
        "a producer that is a graph output has an external f32 reader"
    );

    // Mixed consumer types: no single q8 plane serves the group.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let m8 = b.matmul(rn, &q8_weight("skipf32_mixed_q8", d, od), None);
    let mut w4 = Tensor::new(TensorType::Q4_K, &[d as i64, od as i64, 1, 1]);
    w4.name = "skipf32_mixed_q4".to_string();
    let m4 = b.matmul(rn, &w4, None);
    b.output(m8);
    b.output(m4);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m8, m4]);
    cb.set_fused_a_map(&g);
    assert!(!cb.fused_a_q80_ok(rn));
    assert!(!cb.fused_a_q80_panel_ok(rn));

    // A non-MatMul node between the producer and its q8 consumer is outside
    // the strict window. The loose mode-1 query still accepts the group, so
    // this is the backend map's own contiguity check.
    let name = "skipf32_interleaved_q8";
    register_q8_weight(&cb, name, d, od, true);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let rn = b.rms_norm(x, None, 1e-6);
    let unrelated = b.add(x, x);
    let m = b.matmul(rn, &q8_weight(name, d, od), None);
    b.output(m);
    b.output(unrelated);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m, unrelated]);
    cb.set_fused_a_map(&g);
    assert!(g.fused_a_is_q80_only(rn));
    assert!(cb.fused_a_q80_ok(rn));
    assert!(
        !cb.fused_a_q80_panel_ok(rn),
        "an interleaved non-MatMul node clears the MmqCache dead-write entry"
    );
}

/// #1006: the RMSNorm/SwiGLU dispatch reaches the skip kernels only when the
/// map and policy allow it. The f32 output buffer stays at its sentinel on the
/// skip path and is overwritten on the mode-1 fallback.
#[test]
fn q80_rms_and_swiglu_dispatch_skip_only_on_the_strict_window() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if !cb.state.mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let base = skip_base_cfg();
    let d = 512usize;
    let nt = 16usize;
    let od = 32usize;
    let e = sentinel(d * nt);

    // RMSNorm: one q8 panel-ready consumer.
    let qname = "skipf32_rms_q8";
    register_q8_weight(&cb, qname, d, od, true);
    register_norm_weight(&cb, "skipf32_rms_f32", d);
    let mut b = GraphBuilder::new();
    let x = b.input("x", [d, nt, 1, 1], DType::F32);
    let mut nw = Tensor::new(TensorType::F32, &[d as i64, 1, 1, 1]);
    nw.name = "skipf32_rms_f32".to_string();
    let rn = b.rms_norm(x, Some(&nw), 1e-6);
    let m = b.matmul(rn, &q8_weight(qname, d, od), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[rn, m]);
    cb.set_fused_a_map(&g);
    assert!(cb.fused_a_q80_panel_ok(rn));
    let xb = cb.alloc_buffer(d * nt);
    let out = cb.alloc_buffer(d * nt);
    cb.write_host(xb, &vec![1.0f32; d * nt]).unwrap();
    cb.write_host(out, &e).unwrap();
    crate::testfail::reset_checked();
    crate::config::with_config(base.clone(), || cb.exec_ids(&g.nodes[rn], &[xb], out, None))
        .unwrap();
    cb.synchronize();
    let got = cb.copy_to_host(out).unwrap();
    assert!(same_bits(&got, &e), "RMSNorm skip path must not write f32");

    // Mode 1: the same graph and inputs, but the f32 output must be written.
    cb.write_host(out, &e).unwrap();
    let mut mode1 = base.clone();
    mode1.mmq_a_fuse = 1;
    crate::config::with_config(mode1, || cb.exec_ids(&g.nodes[rn], &[xb], out, None)).unwrap();
    cb.synchronize();
    let got = cb.copy_to_host(out).unwrap();
    assert!(
        !same_bits(&got, &e),
        "mode 1 must write the RMSNorm f32 output"
    );

    // SwiGLU: one q8 panel-ready consumer.
    let qname = "skipf32_swiglu_q8";
    register_q8_weight(&cb, qname, d, od, true);
    let mut b = GraphBuilder::new();
    let gate = b.input("gate", [d, nt, 1, 1], DType::F32);
    let up = b.input("up", [d, nt, 1, 1], DType::F32);
    let sw = b.swiglu(gate, up);
    let m = b.matmul(sw, &q8_weight(qname, d, od), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[sw, m]);
    cb.set_fused_a_map(&g);
    assert!(cb.fused_a_q80_panel_ok(sw));
    let gb = cb.alloc_buffer(d * nt);
    let ub = cb.alloc_buffer(d * nt);
    let out = cb.alloc_buffer(d * nt);
    cb.write_host(gb, &vec![0.5f32; d * nt]).unwrap();
    cb.write_host(ub, &vec![0.25f32; d * nt]).unwrap();
    cb.write_host(out, &e).unwrap();
    crate::config::with_config(base.clone(), || {
        cb.exec_ids(&g.nodes[sw], &[gb, ub], out, None)
    })
    .unwrap();
    cb.synchronize();
    let got = cb.copy_to_host(out).unwrap();
    assert!(same_bits(&got, &e), "SwiGLU skip path must not write f32");

    cb.write_host(out, &e).unwrap();
    let mut legacy = base.clone();
    legacy.no_prefill_gemm = true;
    crate::config::with_config(legacy, || cb.exec_ids(&g.nodes[sw], &[gb, ub], out, None)).unwrap();
    cb.synchronize();
    let got = cb.copy_to_host(out).unwrap();
    assert!(
        !same_bits(&got, &e),
        "legacy prefill must write the SwiGLU f32 output"
    );
}

/// #1006: run one attention Q8OUT skip case through the real backend. The
/// f32 output buffer is a sentinel; a skip case leaves it untouched, while a
/// mode-1/panel-fallback case overwrites it. The helper also pins the layout
/// route (f16 direct, packed q8_0 per-tile, packed q8_0 staged) and the
/// testfail observation counters.
#[allow(clippy::too_many_arguments)]
fn run_attention_skip_case(
    name: &str,
    kv_q8: bool,
    hd: usize,
    nt: usize,
    panel_ready: bool,
    cfg: EngineConfig,
    expect_skip: bool,
    expect_staged: bool,
) {
    use crate::graph::kvformat::KvFormat;
    let mut cb = pool().expect("device must be present: caller probed pool()");
    cb.set_kv_f16_for_test(true);
    if kv_q8 {
        cb.set_kv_q8_for_test();
    }
    let (nh, nk_h) = (4usize, 2usize);
    let nkt = nk_h * hd;
    let dim = nh * hd;
    let n_ctx = 256usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let pos: Vec<usize> = (0..nt).collect();
    let row_words = if kv_q8 {
        KvFormat::Q8_0.row_elems(nkt)
    } else {
        nkt
    };

    let wname = format!("skipf32_attn_{name}");
    register_q8_weight(&cb, &wname, dim, 32, panel_ready);

    let mut b = GraphBuilder::new();
    if kv_q8 {
        b.set_kv_format(KvFormat::Q8_0);
    }
    let q = b.input("q", [dim, nt, 1, 1], DType::F32);
    let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
    let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, n_ctx);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    let m = b.matmul(at, &q8_weight(&wname, dim, 32), None);
    b.output(m);
    let mut g = b.build();
    cuda_nodes(&mut g, &[at, m]);
    cb.set_fused_a_map(&g);
    assert!(g.fused_a_is_q80_only(at));
    assert!(cb.fused_a_q80_ok(at));
    assert!(
        cb.fused_a_q80_panel_ok(at),
        "{name}: raw-panel fallback makes the attention consumer panel-ready"
    );

    let xb_q = cb.alloc_buffer(dim * nt);
    let xb_k = cb.alloc_buffer(nkt * nt);
    let xb_v = cb.alloc_buffer(nkt * nt);
    let xb_p = cb.alloc_buffer(nt);
    let out = cb.alloc_buffer(dim * nt);
    let kreg = cb.alloc_buffer(n_ctx * row_words);
    let vreg = cb.alloc_buffer(n_ctx * row_words);
    let qs: Vec<f32> = (0..dim * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pb: Vec<f32> = pos.iter().map(|&p| f32::from_bits(p as u32)).collect();
    let e = sentinel(dim * nt);
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(xb_k, &ks).unwrap();
    cb.write_host(xb_v, &vs).unwrap();
    cb.write_host(xb_p, &pb).unwrap();
    cb.write_host(kreg, &vec![0f32; n_ctx * row_words]).unwrap();
    cb.write_host(vreg, &vec![0f32; n_ctx * row_words]).unwrap();
    cb.write_host(out, &e).unwrap();
    cb.exec_ids(
        &g.nodes[store],
        &[xb_k, xb_v, xb_p],
        kreg,
        Some((kreg, vreg)),
    )
    .unwrap();
    crate::testfail::reset_checked();
    crate::config::with_config(cfg, || {
        cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], out, Some((kreg, vreg)))
    })
    .unwrap();
    cb.synchronize();
    let got = cb.copy_to_host(out).unwrap();
    let skip = crate::testfail::checked("cuda_attn_q80_skip");
    let fused = crate::testfail::checked("cuda_attn_q80_fused");
    assert!(
        fused > 0,
        "{name}: the q8 attention epilogue must run on both arms"
    );
    if expect_skip {
        assert!(
            same_bits(&got, &e),
            "{name}: skip path must leave the f32 output at the sentinel"
        );
        assert!(skip > 0, "{name}: skip observation must move");
    } else {
        assert!(
            !same_bits(&got, &e),
            "{name}: non-skip path must write the f32 output"
        );
        assert_eq!(skip, 0, "{name}: skip must not run");
    }
    if kv_q8 {
        assert!(
            crate::testfail::checked("cuda_fa_prefill_q8_0") > 0,
            "{name}: packed q8_0 FA prefill must run"
        );
        if expect_staged {
            assert!(
                crate::testfail::checked("cuda_fa_prefill_q8_0_staged") > 0,
                "{name}: expected the once-per-layer f16 staging route"
            );
        } else {
            assert_eq!(
                crate::testfail::checked("cuda_fa_prefill_q8_0_staged"),
                0,
                "{name}: per-tile pack route must not stage the layer plane"
            );
        }
    } else {
        assert!(
            crate::testfail::checked("cuda_fa_prefill_f16") > 0,
            "{name}: f16 FA prefill must run"
        );
    }
}

/// #1006: attention Q8OUT skip covers f16 and packed q8_0 KV (direct and staged)
/// at both head dims, and falls back to mode 1 when the window/policy does not
/// allow skipping.
#[test]
fn q80_attention_skip_f32_covers_routes_and_policy_fallbacks() {
    if pool().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let base = skip_base_cfg();
    if !device().unwrap().mmq_active() {
        eprintln!("skipping: device tier has no MMQ");
        return;
    }

    // Skip arm: f16 (both head dims) and packed q8_0 (direct both head dims,
    // plus the staged route > 128 query rows).
    run_attention_skip_case("f16_hd64", false, 64, 200, true, base.clone(), true, false);
    run_attention_skip_case(
        "f16_hd128",
        false,
        128,
        200,
        true,
        base.clone(),
        true,
        false,
    );
    run_attention_skip_case(
        "q8_hd64_direct",
        true,
        64,
        64,
        true,
        base.clone(),
        true,
        false,
    );
    run_attention_skip_case(
        "q8_hd128_direct",
        true,
        128,
        64,
        true,
        base.clone(),
        true,
        false,
    );
    run_attention_skip_case(
        "q8_hd128_staged",
        true,
        128,
        200,
        true,
        base.clone(),
        true,
        true,
    );

    // Raw-panel fallback: a planeless q8 weight now takes the raw panel and
    // can skip the f32 write; mode 1 keeps the f32 write on the same raw path.
    run_attention_skip_case(
        "no_panel_raw",
        true,
        64,
        64,
        false,
        base.clone(),
        true,
        false,
    );
    let mut mode1_np = base.clone();
    mode1_np.mmq_a_fuse = 1;
    run_attention_skip_case(
        "no_panel_mode1",
        true,
        64,
        64,
        false,
        mode1_np,
        false,
        false,
    );
    let mut mode1 = base.clone();
    mode1.mmq_a_fuse = 1;
    run_attention_skip_case("mode1", true, 64, 64, true, mode1, false, false);
    let mut legacy = base.clone();
    legacy.no_prefill_gemm = true;
    run_attention_skip_case("legacy", true, 64, 64, true, legacy, false, false);
    let mut dump = base.clone();
    dump.graph_dump = Some("/tmp/minfer-skip-attn-graph".to_string());
    run_attention_skip_case("graph_dump", true, 64, 64, true, dump, false, false);
    let mut dump_dir = base.clone();
    dump_dir.dump_dir = Some("/tmp/minfer-skip-attn-dump".to_string());
    run_attention_skip_case("dump_dir", true, 64, 64, true, dump_dir, false, false);
}
