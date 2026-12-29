//! #1189: the decode residual-add + RMSNorm fusion (`FusionPass::fuse_add_rms`).
//!
//! Two gates:
//!
//! * [`decode_add_rms_fusion_topology_and_gates`] builds real Qwen3-0.6B Q8_0
//!   and Qwen2.5-0.5B Q4_K_M decode graphs through the production pipeline
//!   (`build -> assign -> FusionPass`) and pins the rewrite: the builder still
//!   emits the unfused `Add -> RmsNorm` pair; the pass fuses every residual
//!   boundary (`2 * n_layer`: each layer's FFN pre-norm, layers >= 1's attention
//!   pre-norm and the output norm) into one two-input `Op::RmsNorm` with output
//!   `[2*d, 1, 1, 1]`, leaves the layer-0 attention pre-norm single-input, turns
//!   every `RmsNorm` slot into an `Op::View` (offset `d` for the `2 * n_layer -
//!   1` residual windows, offset 0 for the output-norm `y` view), removes every
//!   `Op::Add`, and rewires the matmul group to the fused node. Prefill (both
//!   the G3-tail `n_out = 1` shape and the full `n_out = nt` shape), a partial
//!   offload decode plan and a CPU decode graph stay unfused.
//! * [`fused_add_rms_graph_matches_unfused_and_view_preserves_plane`] runs a
//!   synthetic two-boundary graph through the CUDA allocator: the fused graph's
//!   output is bit-identical to the unfused one, and the residual-window
//!   `Op::View` between the fused producer and its matmul group preserves the
//!   recorded pad40 plane (`MmqCache`) — the property that makes the in-place
//!   rewrite free rather than a re-quantize.

use super::*;
use crate::graph::backend::Backend as _;
use crate::graph::fusion::FusionPass;
use crate::graph::offload::{OffloadPlan, OffloadRequest};
use crate::graph::ops::Op;
use crate::graph::params::{CParams, GraphParams, GraphType};
use crate::graph::ComputeGraph;

fn cached(rel: &str) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    let mut p = std::path::PathBuf::from(home);
    p.push(".cache/minfer/models/hf/Qwen");
    p.push(rel);
    p.exists().then_some(p)
}

fn count(g: &ComputeGraph, f: impl Fn(&Op) -> bool) -> usize {
    g.nodes.iter().filter(|n| f(&n.op)).count()
}

fn two_input_norms(g: &ComputeGraph) -> usize {
    g.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::RmsNorm { .. }) && n.src.len() == 2)
        .count()
}

fn adds(g: &ComputeGraph) -> usize {
    count(g, |op| matches!(op, Op::Add))
}

fn views(g: &ComputeGraph) -> usize {
    count(g, |op| matches!(op, Op::View { .. }))
}

/// The production pipeline up to (and including) `FusionPass`, on a fresh
/// allocator: `plan.gpu_layers > 0` enables the CUDA backend, `0` is CPU-only.
fn run_pipeline(
    model: &dyn crate::models::ModelDef,
    params: &GraphParams,
    plan: OffloadPlan,
) -> (ComputeGraph, usize) {
    let mut alloc = GraphAllocator::new();
    if plan.gpu_layers > 0 {
        assert!(alloc.enable_cuda(), "the #1189 gate needs a CUDA device");
    }
    alloc.set_offload_plan(Some(plan));
    let mut g = model.build_graph(params);
    BackendScheduler::new().assign_backends(&mut g, &alloc);
    let backends = alloc.fusion_backends();
    let fused = FusionPass::new().run(&mut g, &backends, &|g, id| {
        g.node(id)
            .backend
            .and_then(|b| alloc.fusion_backend_index(b))
    });
    (g, fused)
}

/// Shared topology assertions for one model's decode/prefill/offload graphs.
fn check_model_graphs(
    model: &dyn crate::models::ModelDef,
    n_layer: usize,
    ne: usize,
    kv: crate::graph::kvformat::KvFormat,
    tag: &str,
) {
    let base = CParams {
        n_ctx: 64,
        flash_attn: false,
        explicit_span: false,
        kv_map: false,
        gpu: true,
        gpu_layers: usize::MAX,
        kv_format: kv,
        fuse_qkv: true,
        fuse_ffn: false,
    };
    let decode = GraphParams {
        n_tokens: 1,
        n_out: 1,
        gtype: GraphType::Decode,
        cparams: base,
        weights_version: 1,
    };

    // The builder alone keeps the unfused pair: the fusion is the pass's job.
    let built = model.build_graph(&decode);
    assert_eq!(
        adds(&built),
        2 * n_layer,
        "[{tag}] the builder emits one Add per residual boundary"
    );
    assert_eq!(
        two_input_norms(&built),
        0,
        "[{tag}] the builder emits single-input norms"
    );
    assert_eq!(views(&built), 0, "[{tag}] the builder emits no views");

    // Decode on a full-GPU CUDA plan: every boundary fused in place.
    // `fuse_ffn` is off in this fixture, so the un-fused FFN is `silu + mul`
    // and the SwiGLU rule folds one pair per layer; the rest of `fused` must be
    // exactly the residual boundaries.
    let swiglu = count(&built, |op| matches!(op, Op::Silu));
    let (g, fused) = run_pipeline(model, &decode, OffloadPlan::all_on_device(n_layer));
    assert_eq!(
        fused,
        swiglu + 2 * n_layer,
        "[{tag}] one fusion per residual boundary (FFN pre-norm per layer, \
         attention pre-norm for layers >= 1, output norm) plus {swiglu} SwiGLU folds"
    );
    assert_eq!(adds(&g), 0, "[{tag}] no standalone Open::Add survives");
    assert_eq!(two_input_norms(&g), 2 * n_layer, "[{tag}] fused norms");
    assert_eq!(
        count(&g, |op| matches!(op, Op::RmsNorm { .. })),
        2 * n_layer + 1,
        "[{tag}] the norm node count is unchanged (layer 0's attention pre-norm stays)"
    );
    let window_d = g
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::View { offset, .. } if offset == ne))
        .count();
    let window_0 = g
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::View { offset, .. } if offset == 0))
        .count();
    assert_eq!(
        (window_d, window_0),
        (2 * n_layer - 1, 1),
        "[{tag}] 2*n_layer-1 residual windows at offset d + one zero-offset output view"
    );
    assert_eq!(views(&g), 2 * n_layer, "[{tag}] no other view exists");

    for n in &g.nodes {
        if matches!(n.op, Op::RmsNorm { .. }) && n.src.len() == 2 {
            assert_eq!(
                n.out_shape,
                [2 * ne, 1, 1, 1],
                "[{tag}] fused node '{}' output shape",
                n.name
            );
            for &s in &n.src {
                assert_eq!(
                    g.node(s).out_shape,
                    [ne, 1, 1, 1],
                    "[{tag}] fused node '{}' input shape",
                    n.name
                );
            }
        }
        if let Op::View { offset, shape } = n.op {
            assert_eq!(shape, [ne, 1, 1, 1], "[{tag}] window '{}' shape", n.name);
            let parent = g.node(n.src[0]);
            assert!(
                matches!(parent.op, Op::RmsNorm { .. }) && parent.src.len() == 2,
                "[{tag}] window '{}' parent is not a fused norm",
                n.name
            );
            assert_eq!(
                parent.out_shape,
                [2 * ne, 1, 1, 1],
                "[{tag}] window '{}' parent shape",
                n.name
            );
            let alias = n
                .view
                .unwrap_or_else(|| panic!("[{tag}] view '{}' alias", n.name));
            assert_eq!(
                (alias.src, alias.offset),
                (n.src[0], offset),
                "[{tag}] view '{}' alias must match its src and offset",
                n.name
            );
        }
    }

    // The output norm fuses the last FFN residual add; lm_head reads it through
    // the zero-offset view of that fused node.
    let lm_head = g
        .nodes
        .iter()
        .rev()
        .find(|n| matches!(n.op, Op::MatMul { .. }))
        .expect("lm_head matmul");
    let out_view = g.node(lm_head.src[0]);
    assert!(
        matches!(out_view.op, Op::View { offset: 0, .. }),
        "[{tag}] lm_head must read the output norm through its zero-offset view"
    );
    let out_fused = g.node(out_view.src[0]);
    assert!(
        matches!(out_fused.op, Op::RmsNorm { .. }) && out_fused.src.len() == 2,
        "[{tag}] output norm is not the fused two-input form"
    );
    assert_eq!(out_fused.out_shape, [2 * ne, 1, 1, 1]);

    // Prefill stays unfused: the full shape and the production G3-tail shape
    // (`n_out = 1`, whose output-norm boundary is `[d, 1, 1, 1]` while the
    // layers are prefill-shaped — the layer gate must reject it).
    for (nt, n_out) in [(4usize, 1usize), (4, 4)] {
        let p = GraphParams {
            n_tokens: nt,
            n_out,
            gtype: GraphType::Prefill,
            cparams: base,
            weights_version: 1,
        };
        let (pg, fused) = run_pipeline(model, &p, OffloadPlan::all_on_device(n_layer));
        let silu_p = count(&pg, |op| matches!(op, Op::Silu));
        assert_eq!(
            fused, silu_p,
            "[{tag}] prefill nt={nt} n_out={n_out} fuses only the SwiGLU pairs"
        );
        assert_eq!(two_input_norms(&pg), 0);
        assert_eq!(adds(&pg), 2 * n_layer);
        assert_eq!(views(&pg), 0);
    }

    // A partial offload plan keeps the exact unfused cross-layer graph.
    let partial = GraphParams {
        cparams: CParams {
            gpu_layers: n_layer - 1,
            ..base
        },
        ..decode.clone()
    };
    let (hg, fused) = run_pipeline(
        model,
        &partial,
        OffloadPlan {
            gpu_layers: n_layer - 1,
            n_layers: n_layer,
        },
    );
    let silu_h = count(&hg, |op| matches!(op, Op::Silu));
    assert_eq!(
        fused, silu_h,
        "[{tag}] partial offload decode fuses only the SwiGLU pairs"
    );
    assert_eq!(two_input_norms(&hg), 0);
    assert_eq!(adds(&hg), 2 * n_layer);

    // A CPU decode graph has no CUDA node at all and stays unfused.
    let cpu = GraphParams {
        cparams: CParams {
            gpu: false,
            gpu_layers: 0,
            ..base
        },
        ..decode.clone()
    };
    let (cg, fused) = run_pipeline(model, &cpu, OffloadPlan::all_on_cpu(n_layer));
    let silu_c = count(&cg, |op| matches!(op, Op::Silu));
    assert_eq!(
        fused, silu_c,
        "[{tag}] CPU decode fuses only the SwiGLU pairs"
    );
    assert_eq!(two_input_norms(&cg), 0);
    assert_eq!(adds(&cg), 2 * n_layer);
}

/// #1189: the decode residual-add + RMSNorm fusion topology and gates.
#[test]
fn decode_add_rms_fusion_topology_and_gates() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();

    // Qwen3-0.6B Q8_0 (README primary decode cell).
    if let Some(path) = cached("Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf") {
        let gguf = crate::gguf::load_gguf_model(&path).expect("parse GGUF");
        let model =
            crate::models::load_model_configured(&gguf, "", OffloadRequest::Default, Some("f16"))
                .expect("load a #1189 gate engine");
        assert_eq!(
            model.device(),
            crate::models::Device::Cuda,
            "the #1189 gate needs the CUDA path"
        );
        let q3: &crate::models::qwen3::Qwen3Model =
            model.as_any().downcast_ref().expect("qwen3 model");
        check_model_graphs(
            model.as_ref(),
            q3.layers.len(),
            q3.hparams.n_embd as usize,
            q3.kv_format,
            "qwen3-0.6b-q8_0",
        );
    } else {
        eprintln!("Qwen3-0.6B Q8_0 not cached; skipping its #1189 topology arm");
    }

    // Qwen2.5-0.5B Q4_K_M (README decode control).
    if let Some(path) = cached("Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf") {
        let gguf = crate::gguf::load_gguf_model(&path).expect("parse GGUF");
        let model =
            crate::models::load_model_configured(&gguf, "", OffloadRequest::Default, Some("f16"))
                .expect("load a #1189 gate engine");
        assert_eq!(
            model.device(),
            crate::models::Device::Cuda,
            "the #1189 gate needs the CUDA path"
        );
        let q2: &crate::models::qwen2::Qwen2Model =
            model.as_any().downcast_ref().expect("qwen2 model");
        check_model_graphs(
            model.as_ref(),
            q2.layers.len(),
            q2.hparams.n_embd as usize,
            q2.kv_format,
            "qwen2.5-0.5b-q4_k_m",
        );
    } else {
        eprintln!("Qwen2.5-0.5B Q4_K_M not cached; skipping its #1189 topology arm");
    }
}

/// Deterministic synthetic weights: a unit norm vector and two q8_0 matrices
/// (`od1` and `od2` rows) with f16 scale 0.01..0.02 and signed payloads.
fn synthetic_weights(d: usize, od1: usize, od2: usize) -> (Tensor, Tensor, Tensor) {
    let st = crate::cuda::CudaState::get().expect("CUDA state");
    let norm_raw: Vec<u8> = vec![1.0f32; d]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    st.register_weight("arnq_syn_norm", &norm_raw);
    let mut norm = Tensor::new(TensorType::F32, &[d as i64, 1, 1, 1]);
    norm.name = "arnq_syn_norm".to_string();
    let mut out = Vec::new();
    for (name, od) in [("arnq_syn_w1", od1), ("arnq_syn_w2", od2)] {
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
        st.register_weight(name, &raw);
        let mut w = Tensor::new(TensorType::Q8_0, &[d as i64, od as i64, 1, 1]);
        w.name = name.to_string();
        out.push(w);
    }
    let mut it = out.into_iter();
    (norm, it.next().unwrap(), it.next().unwrap())
}

/// Two-boundary synthetic decode graph: `h1 = a + b`, `y1 = rms(h1)`,
/// `m1 = y1 * W1` (square, so `m1` is `[d]`), `h2 = h1 + m1`, `y2 = rms(h2)`,
/// `out = y2 * W2` (`od` rows). Mirrors the model wiring: the first add's
/// residual stream is read by the second add; the second add is the final
/// output-norm boundary.
fn synthetic_graph(norm: &Tensor, w1: &Tensor, w2: &Tensor, d: usize) -> ComputeGraph {
    let mut b = GraphBuilder::new();
    let a = b.input("a", [d, 1, 1, 1], DType::F32);
    let bb = b.input("b", [d, 1, 1, 1], DType::F32);
    let h1 = b.add(a, bb);
    let n1 = b.rms_norm(h1, Some(norm), 1e-5);
    let m1 = b.matmul(n1, w1, None);
    let h2 = b.add(h1, m1);
    let n2 = b.rms_norm(h2, Some(norm), 1e-5);
    let out = b.matmul(n2, w2, None);
    b.output(out);
    b.build()
}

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

/// #1189: the fused graph's output is bit-identical to the unfused graph, and
/// the residual-window `Op::View` preserves the fused producer's recorded pad40
/// plane (a `View` is a no-op node, so the pointer-keyed `MmqCache` entry stays
/// valid).
#[test]
fn fused_add_rms_graph_matches_unfused_and_view_preserves_plane() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    let d = 1024usize;
    let od = 32usize;
    let (norm, w1, w2) = synthetic_weights(d, d, od);
    let a = gen(d, 0x1189_0001);
    let bv = gen(d, 0x1189_0002);

    // --- arm A: unfused (no FusionPass), through the CUDA allocator ---
    let mut alloc_u = GraphAllocator::new();
    assert!(alloc_u.enable_cuda(), "the #1189 gate needs a CUDA device");
    alloc_u.set_offload_plan(Some(OffloadPlan::all_on_device(1)));
    let mut gu = synthetic_graph(&norm, &w1, &w2, d);
    BackendScheduler::new().assign_backends(&mut gu, &alloc_u);
    assert_eq!(adds(&gu), 2, "the unfused arm keeps both Adds");
    alloc_u.alloc_graph(&gu).expect("alloc unfused");
    alloc_u.fill_input(&gu, "a", &a).expect("fill a");
    alloc_u.fill_input(&gu, "b", &bv).expect("fill b");
    BackendScheduler::new()
        .execute(&gu, &mut alloc_u)
        .expect("execute unfused");
    let want = alloc_u.copy_to_cpu(gu.outputs[0]).expect("read unfused");
    assert_eq!(want.len(), od);

    // --- arm B: fused (FusionPass), same graph shape through a fresh allocator ---
    let mut alloc_f = GraphAllocator::new();
    assert!(alloc_f.enable_cuda(), "the #1189 gate needs a CUDA device");
    alloc_f.set_offload_plan(Some(OffloadPlan::all_on_device(1)));
    let mut g = synthetic_graph(&norm, &w1, &w2, d);
    BackendScheduler::new().assign_backends(&mut g, &alloc_f);
    let backends = alloc_f.fusion_backends();
    let fused = FusionPass::new().run(&mut g, &backends, &|g, id| {
        g.node(id)
            .backend
            .and_then(|b| alloc_f.fusion_backend_index(b))
    });
    assert_eq!(fused, 2, "both residual boundaries fuse");
    assert_eq!(adds(&g), 0, "no standalone Add survives");
    assert_eq!(two_input_norms(&g), 2, "two two-input norms");
    let wd = g
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::View { offset, .. } if offset == d))
        .count();
    let w0 = g
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::View { offset, .. } if offset == 0))
        .count();
    assert_eq!((wd, w0), (1, 1), "one residual window + one output y view");
    alloc_f.alloc_graph(&g).expect("alloc fused");
    alloc_f.fill_input(&g, "a", &a).expect("fill a");
    alloc_f.fill_input(&g, "b", &bv).expect("fill b");
    BackendScheduler::new()
        .execute(&g, &mut alloc_f)
        .expect("execute fused");
    let got = alloc_f.copy_to_cpu(g.outputs[0]).expect("read fused");
    assert_eq!(got.len(), want.len());
    for (i, (x, y)) in got.iter().zip(&want).enumerate() {
        assert!(
            x.to_bits() == y.to_bits(),
            "fused vs unfused output differs at {i}: {x} ({:#010x}) vs {y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }

    // --- direct View / MmqCache probe: the residual window must not clear the
    //     plane the fused producer recorded against y.
    let mut cb = pool().expect("CUDA backend");
    let mut g2 = synthetic_graph(&norm, &w1, &w2, d);
    for n in &mut g2.nodes {
        if !n.is_input() {
            n.backend = Some(crate::graph::Backend::CUDA);
        }
    }
    let cuda_backends: [&dyn crate::graph::backend::Backend; 1] = [&cb];
    let fused = FusionPass::new().run(&mut g2, &cuda_backends, &|g, id| {
        (g.node(id).backend == Some(crate::graph::Backend::CUDA)).then_some(0)
    });
    assert_eq!(
        fused, 2,
        "the synthetic graph fuses against the bare backend"
    );
    cb.set_fused_a_map(&g2);
    let f1 = g2
        .nodes
        .iter()
        .find(|n| n.name == "add_rms_norm")
        .expect("fused node")
        .id;
    let win = g2
        .nodes
        .iter()
        .find(|n| n.name == "residual_window")
        .expect("residual window")
        .id;
    let ba = cb.alloc_buffer(d);
    let bb = cb.alloc_buffer(d);
    let bf = cb.alloc_buffer(2 * d);
    cb.write_host(ba, &a).unwrap();
    cb.write_host(bb, &bv).unwrap();
    cb.exec_ids(&g2.nodes[f1], &[ba, bb], bf, None)
        .expect("fused producer executes");
    let base = cb.ptr_of(bf).expect("fused buffer ptr") as usize;
    assert!(
        cb.state.mmq_cache_has_plane_for_test(base, 1, d),
        "the fused producer must record the pad40 plane at its y pointer"
    );
    // The residual window is the next node in build order; executing its View
    // (a no-op alias) must leave the recorded plane active.
    cb.exec_ids(&g2.nodes[win], &[bf], bf, None)
        .expect("residual window view executes");
    assert!(
        cb.state.mmq_cache_has_plane_for_test(base, 1, d),
        "an Op::View between the fused producer and its matmul group must preserve the plane"
    );
}
