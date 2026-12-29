//! #1189: the decode residual-add + RMSNorm fusion (CUDA only).
//!
//! The decode graph computes `h = residual + update` (`Op::Add`) and immediately
//! `y = rms_norm(h) * w` (`Op::RmsNorm`). On CUDA one kernel
//! (`add_rms_norm_quant_pad40`) does both: it writes `h` and `y` and the pad40
//! q8_0 plane in one launch. This pass rewrites the pair **in place**, so node
//! ids, node count and build order are unchanged and the allocator / capture
//! uid see the same topology skeleton:
//!
//! * the `Add` node becomes the fused two-input `Op::RmsNorm` with output
//!   `[2*d, 1, 1, 1]` — `y` at offset 0 and `h` at offset `d` — keeping the
//!   `RmsNorm` node's weight metadata and `eps`;
//! * the `RmsNorm` node becomes the residual window: an `Op::View` at offset
//!   `d` of the fused node, consumed by the residual chain. When the add's
//!   residual has no other reader (the output norm), it becomes a zero-offset
//!   view of `y` instead, so the `y` consumer keeps its node handle;
//! * every `y` consumer of the old norm is rewired to the fused node (its
//!   buffer base is `y`), and every other consumer of the old add is rewired to
//!   the residual window (offset `d`).
//!
//! A `View` is a no-op node, so the CUDA backend preserves the activation
//! quantize memo across it (`execute_node_inner`): the plane recorded by the
//! fused node stays valid for the matmul group that reads `y` through the view
//! slot it replaces (an offset-0 view keeps the pointer, a non-zero offset
//! changes it and misses, as the pointer-keyed cache requires).
//!
//! The gate is structural, never a heuristic (all conditions are required):
//!
//! 1. every non-input node is assigned the CUDA backend — a full-GPU decode
//!    plan; CPU, Metal and partial-offload graphs keep the unfused pair;
//! 2. the graph is decode: every layer-tagged node has `out_shape[1] == 1`.
//!    This excludes the G3 tail graph, whose output-norm boundary is
//!    `[d, 1, 1, 1]` while its layers are prefill-shaped;
//! 3. the assigned backend advertises `FusedOp::AddRmsNorm`;
//! 4. a candidate `RmsNorm { eps }` is single-source over an `Op::Add` of two
//!    f32 operands with the same `[d, 1, 1, 1]` shape, `d % 32 == 0`; neither
//!    node is a graph output;
//! 5. the norm's consumers are only the matmul-group nodes whose length checks
//!    accept a `2*d` buffer (`MatMul`, `FusedFFN`, `FusedQKV`, `FusedQkvNorm`),
//!    and the add's consumers other than that norm are only candidate adds (the
//!    residual chain: this layer's FFN add or the next layer's attention add).
//!
//! Anything else leaves the whole graph unfused.

use super::ops::{FusedOp, NodeMeta, Op};
use super::{Backend, ComputeGraph, ViewAlias};

/// Rewrite every decode residual boundary `Add -> RmsNorm` in place; see the
/// module docs for the gate. Returns the number of boundaries fused.
pub(crate) fn fuse_add_rms(
    graph: &mut ComputeGraph,
    backends: &[&dyn super::backend::Backend],
    backend_of: &dyn Fn(&ComputeGraph, usize) -> Option<usize>,
) -> usize {
    let n = graph.n_nodes();
    if n == 0 {
        return 0;
    }
    // 1. Full-GPU CUDA graph.
    if graph
        .nodes
        .iter()
        .any(|node| !node.is_input() && node.backend != Some(Backend::CUDA))
    {
        return 0;
    }
    // 2. Decode graph: every layer-tagged activation node has one token row.
    //    The two persistent-region nodes (`KvcacheLoad`/`KvcacheStore`) are
    //    shaped `[nkt, n_ctx, 1, 1]` by the arena, not by the step.
    if !graph
        .nodes
        .iter()
        .filter(|node| node.layer.is_some())
        .filter(|node| !matches!(node.op, Op::KvcacheLoad { .. } | Op::KvcacheStore { .. }))
        .all(|node| node.out_shape[1] == 1)
    {
        return 0;
    }
    // 3. The CUDA backend claims the fused op (the same capability gate the
    //    SwiGLU rule uses).
    let Some(first) = graph.nodes.iter().find(|node| !node.is_input()) else {
        return 0;
    };
    let Some(bi) = backend_of(graph, first.id) else {
        return 0;
    };
    if !backends[bi].supports_fused(&FusedOp::AddRmsNorm) {
        return 0;
    }

    // 4. Candidate pairs: RmsNorm(Add(a, b)) -> (add id, rms id).
    let mut add_of_rms = vec![usize::MAX; n];
    let mut rms_of_add = vec![usize::MAX; n];
    for id in 0..n {
        let node = &graph.nodes[id];
        if !matches!(node.op, Op::RmsNorm { .. })
            || node.src.len() != 1
            || node.out_dtype != crate::graph::DType::F32
        {
            continue;
        }
        let shape = node.out_shape;
        if shape[1] != 1 || shape[2] != 1 || shape[3] != 1 || shape[0] == 0 || shape[0] % 32 != 0 {
            continue;
        }
        let a_id = node.src[0];
        let add = &graph.nodes[a_id];
        if !matches!(add.op, Op::Add)
            || add.src.len() != 2
            || add.out_shape != shape
            || add.out_dtype != node.out_dtype
        {
            continue;
        }
        if graph.nodes[add.src[0]].out_shape != shape || graph.nodes[add.src[1]].out_shape != shape
        {
            continue;
        }
        if graph.outputs.contains(&id) || graph.outputs.contains(&a_id) {
            continue;
        }
        if rms_of_add[a_id] != usize::MAX {
            continue;
        }
        add_of_rms[id] = a_id;
        rms_of_add[a_id] = id;
    }
    if rms_of_add.iter().all(|&r| r == usize::MAX) {
        return 0;
    }

    // 5. Validate every consumer of a candidate node before rewriting anything
    //    (all-or-nothing: an unexpected consumer keeps the graph unfused).
    let mut has_residual_reader = vec![false; n];
    for id in 0..n {
        let node = &graph.nodes[id];
        for &s in &node.src {
            if add_of_rms[s] != usize::MAX {
                // `s` is a candidate norm: its readers must accept a 2*d input.
                if !matches!(
                    node.op,
                    Op::MatMul { .. }
                        | Op::FusedFFN
                        | Op::FusedQKV { .. }
                        | Op::FusedQkvNorm { .. }
                ) {
                    return 0;
                }
            }
            if rms_of_add[s] != usize::MAX && id != rms_of_add[s] {
                // `s` is a candidate add read by something other than its norm:
                // only the residual chain (a candidate add) may read it.
                if !matches!(node.op, Op::Add) || rms_of_add[id] == usize::MAX {
                    return 0;
                }
                has_residual_reader[s] = true;
            }
        }
    }

    // Rewrite in node order. Every residual reader of an add has a larger id
    // than that add (the FFN add / next layer's attention add is built after
    // its norm), so a reader's src is rewritten before its own pair is fused.
    let mut fused = 0usize;
    for a_id in 0..n {
        let r_id = rms_of_add[a_id];
        if r_id == usize::MAX {
            continue;
        }
        let (eps, r_meta, r_layer, r_backend, d) = {
            let r = &graph.nodes[r_id];
            let Op::RmsNorm { eps } = r.op else {
                unreachable!("candidate norm is an Op::RmsNorm")
            };
            (eps, r.meta.clone(), r.layer, r.backend, r.out_shape[0])
        };
        let a_src = graph.nodes[a_id].src.clone();
        let residual_reader = has_residual_reader[a_id];

        // The Add slot becomes the fused two-input norm: y at offset 0, h at d.
        {
            let f = &mut graph.nodes[a_id];
            f.name = "add_rms_norm".to_string();
            f.op = Op::RmsNorm { eps };
            f.src = a_src;
            f.out_shape = [2 * d, 1, 1, 1];
            f.out_dtype = crate::graph::DType::F32;
            f.meta = r_meta;
            f.view = None;
            f.layer = r_layer;
            f.backend = r_backend;
        }
        // The RmsNorm slot becomes the residual window — or, with no residual
        // reader (the output norm), a zero-offset y view so its consumer keeps
        // the same node handle.
        {
            let w = &mut graph.nodes[r_id];
            let offset = if residual_reader { d } else { 0 };
            w.name = if residual_reader {
                "residual_window".to_string()
            } else {
                "add_rms_norm_y".to_string()
            };
            w.op = Op::View {
                offset,
                shape: [d, 1, 1, 1],
            };
            w.src = vec![a_id];
            w.out_shape = [d, 1, 1, 1];
            w.out_dtype = crate::graph::DType::F32;
            w.meta = NodeMeta::None;
            w.view = Some(ViewAlias { src: a_id, offset });
            w.backend = r_backend;
        }
        // Swap the two handles in every other node: y readers move to the fused
        // node (base = y), residual readers move to the window (base + d). The
        // output-norm pair has no residual reader, so its y reader keeps the
        // zero-offset view and needs no rewire.
        if residual_reader {
            for id in 0..n {
                if id == a_id || id == r_id {
                    continue;
                }
                let node = &mut graph.nodes[id];
                for s in &mut node.src {
                    if *s == a_id {
                        *s = r_id;
                    } else if *s == r_id {
                        *s = a_id;
                    }
                }
                if let Some(v) = node.view.as_mut() {
                    if v.src == a_id {
                        v.src = r_id;
                    } else if v.src == r_id {
                        v.src = a_id;
                    }
                }
            }
        }
        fused += 1;
    }
    fused
}
