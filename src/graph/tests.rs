//! `#[cfg(test)] mod tests` for `src/graph/mod.rs` — extracted so a non-test
//! build does not parse it. See the parent module for the docs.
use super::*;
use crate::graph::builder::GraphBuilder;

fn chain_graph(n_ops: usize) -> ComputeGraph {
    // input -> silu -> add -> silu -> add -> ... (linear chain)
    let mut b = GraphBuilder::new();
    let x = b.input("x", [4, 1, 1, 1], DType::F32);
    let mut h = x;
    for i in 0..n_ops {
        h = if i % 2 == 0 { b.silu(h) } else { b.add(h, x) };
    }
    b.output(h);
    b.build()
}

#[test]
fn topo_order_validates_chain() {
    let g = chain_graph(4);
    let order = g.topo_order().unwrap();
    assert_eq!(order.len(), g.n_nodes());
    // every node appears before its consumers
    for node in &g.nodes {
        for &s in &node.src {
            let ps = order.iter().position(|&x| x == s).unwrap();
            let pn = order.iter().position(|&x| x == node.id).unwrap();
            assert!(ps < pn, "src {} must precede consumer {}", s, node.id);
        }
    }
}

/// #98: `add(x, x)` lists one predecessor twice, which is one edge read
/// twice — not two edges. The in-degree pass must count it once (the
/// release pass already decrements once per node), or the validator reports
/// a false cycle and `GraphAllocator::alloc_graph` refuses a legal DAG.
#[test]
fn topo_order_accepts_a_repeated_source() {
    let mut b = GraphBuilder::new();
    let x = b.input("x", [4, 1, 1, 1], DType::F32);
    let double = b.add(x, x);
    b.output(double);
    let g = b.build();
    let order = g.topo_order().expect("add(x, x) is acyclic");
    assert_eq!(order.len(), g.n_nodes(), "every node must be ordered");
    let px = order.iter().position(|&i| i == x).unwrap();
    let pd = order.iter().position(|&i| i == double).unwrap();
    assert!(px < pd, "the source must precede its consumer");
}

#[test]
fn topo_order_detects_cycle() {
    // hand-built cycle: a -> b -> a
    let mut g = ComputeGraph::default();
    g.nodes.push(CNode {
        id: 0,
        name: "a".into(),
        op: Op::Add,
        src: vec![1],
        out_shape: [1, 1, 1, 1],
        out_dtype: DType::F32,
        backend: None,
        meta: NodeMeta::None,
        view: None,
        layer: None,
    });
    g.nodes.push(CNode {
        id: 1,
        name: "b".into(),
        op: Op::Add,
        src: vec![0],
        out_shape: [1, 1, 1, 1],
        out_dtype: DType::F32,
        backend: None,
        meta: NodeMeta::None,
        view: None,
        layer: None,
    });
    assert_eq!(
        g.topo_order().unwrap_err(),
        "cycle detected: 0/2 nodes ordered",
        "a genuine cycle must still be refused by the cycle check itself, \
         not by some other error the repeated-source fix might have introduced"
    );
}

#[test]
fn op_partial_eq_compares_payloads() {
    assert_eq!(Op::RmsNorm { eps: 1e-5 }, Op::RmsNorm { eps: 1e-5 });
    assert_ne!(Op::RmsNorm { eps: 1e-5 }, Op::RmsNorm { eps: 1e-6 });
    assert_ne!(
        Op::MatMul { transpose_b: true },
        Op::MatMul { transpose_b: false }
    );
    assert_eq!(Op::KvcacheLoad { layer: 2 }, Op::KvcacheLoad { layer: 2 });
    assert_ne!(Op::KvcacheLoad { layer: 2 }, Op::KvcacheLoad { layer: 3 });
}

#[test]
fn dtype_size() {
    assert_eq!(DType::F32.size(), 4);
    assert_eq!(DType::F16.size(), 2);
    assert_eq!(DType::I32.size(), 4);
    assert_eq!(DType::Q8_0.size(), 1);
}

// ────────────────────────────────────────────────────────────────────────────
// #239: items moved out of `mod.rs` (bucket B of the dead-code census — the only
// test caller, `graph::tests::dtype_size`, already lives in this subtree).
// ────────────────────────────────────────────────────────────────────────────

impl DType {
    /// Bytes per element (Q8_0 = 1 byte per quantized element block member;
    /// actual block layout is a backend concern).
    ///
    /// Test-only (#239): driven by `graph::tests::dtype_size`.
    pub fn size(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::I32 => 4,
            DType::Q8_0 => 1,
        }
    }
}

/// #878 step 2: the fusion query must read the graph's real consumers — a q8_0
/// GEMM reads the native pad40 plane, so it is *not* a reason to skip the f32
/// write; a K-quant GEMM is. Views between the producer and the GEMM do not
/// hide the consumer, and a dead output is never "fusable".
#[test]
fn fused_a_query_reads_the_matmul_consumers_weight_types() {
    use crate::tensor::{Tensor, TensorType};

    fn weight(ttype: TensorType, name: &str) -> Tensor {
        // GGUF metadata order is [in, out]; the payload is never touched here.
        let mut t = Tensor::new(ttype, &[8, 4, 1, 1]);
        t.name = name.to_string();
        t
    }

    // 1) a K-quant consumer: the fused producer may skip its f32 write.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(n, &weight(TensorType::Q4_K, "w4k"), None);
    b.output(m);
    let g = b.build();
    assert!(
        g.fused_a_is_transposed_only(n),
        "a q4_K consumer is the fused producer's case"
    );
    assert!(!g.fused_a_is_q80_only(n));
    assert_eq!(g.matmul_consumers(n), vec![(m, Some(TensorType::Q4_K))]);

    // 2) a q8_0 consumer: native pad40, so the f32 write must happen.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(n, &weight(TensorType::Q8_0, "w80"), None);
    b.output(m);
    let g = b.build();
    assert!(
        !g.fused_a_is_transposed_only(n),
        "a q8_0 consumer reads the native plane"
    );
    assert!(
        g.fused_a_is_q80_only(n),
        "a q8_0-only consumer group takes the panel-A fusion"
    );
    assert_eq!(g.matmul_consumers(n), vec![(m, Some(TensorType::Q8_0))]);

    // 3) a non-matmul consumer: not fusable.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    // a non-inplace consumer (`Silu` aliases its input, so it is not an edge)
    let s = b.add(n, x);
    b.output(s);
    let g = b.build();
    assert!(
        !g.fused_a_is_transposed_only(n),
        "a non-matmul consumer needs the f32 value"
    );
    assert!(!g.fused_a_is_q80_only(n));
    // The list identity for a non-matmul consumer is conservative (the scan
    // reports "not a matmul" rather than naming the consumer); the predicate is
    // what the fusion policy reads, and it must be false.
    let _ = s;

    // 4) an output with no consumer is never fusable (a dead write would be read
    //    as "skip the f32 output" while nobody consumes the plane).
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    b.output(x);
    let g = b.build();
    assert!(!g.fused_a_is_transposed_only(n));
    assert!(!g.fused_a_is_q80_only(n));
    assert_eq!(g.matmul_consumers(n), vec![(n, None)]);

    // 5) mixed q4_K + q8_0 consumers: no single plane serves both, so neither
    //    fusion arm may run (the f32 output stays the source of truth).
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let m4 = b.matmul(n, &weight(TensorType::Q4_K, "w4k_mix"), None);
    let m8 = b.matmul(n, &weight(TensorType::Q8_0, "w80_mix"), None);
    b.output(m4);
    b.output(m8);
    let g = b.build();
    assert!(!g.fused_a_is_transposed_only(n));
    assert!(!g.fused_a_is_q80_only(n));
}

/// #1006/#1013: skip-write needs a stricter window than the mode-1 consumer
/// query: every direct consumer must be a plain MatMul, and the group must be
/// the immediately following nodes so no non-MatMul clears the MmqCache entry.
/// The K-quant mode-2 gate shares this query, so the same shapes are covered
/// for Q4_K consumers and a direct View.
#[test]
fn direct_matmul_consumer_window_requires_a_contiguous_matmul_group() {
    use crate::tensor::{Tensor, TensorType};

    fn weight(ttype: TensorType, name: &str) -> Tensor {
        let mut t = Tensor::new(ttype, &[8, 4, 1, 1]);
        t.name = name.to_string();
        t
    }

    // A contiguous group of two q8_0 MatMuls is the safe skip-write window.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let m1 = b.matmul(n, &weight(TensorType::Q8_0, "w1"), None);
    let m2 = b.matmul(n, &weight(TensorType::Q8_0, "w2"), None);
    b.output(m1);
    b.output(m2);
    let g = b.build();
    assert_eq!(g.direct_matmul_consumer_window(n), Some(vec![m1, m2]));
    assert!(g.fused_a_is_q80_only(n));

    // A direct non-MatMul consumer is not skip-safe.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let m = b.matmul(n, &weight(TensorType::Q8_0, "w3"), None);
    let s = b.add(n, x);
    b.output(m);
    b.output(s);
    let g = b.build();
    assert_eq!(g.direct_matmul_consumer_window(n), None);

    // A non-MatMul node between the producer and its MatMul consumers clears
    // the MmqCache entry. The loose mode-1 query would still accept the group;
    // the strict skip query must not.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let unrelated = b.add(x, x);
    let m = b.matmul(n, &weight(TensorType::Q8_0, "w4"), None);
    b.output(m);
    b.output(unrelated);
    let g = b.build();
    assert_eq!(g.direct_matmul_consumer_window(n), None);
    assert!(
        g.fused_a_is_q80_only(n),
        "the mode-1 query only sees the q8_0 MatMul and ignores the interleaved node"
    );

    // The same contiguous shape with Q4_K consumers is the K-quant mode-2
    // candidate. The strict query returns the group; the loose #878 query also
    // accepts it (mode 1).
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let m1 = b.matmul(n, &weight(TensorType::Q4_K, "w4k1"), None);
    let m2 = b.matmul(n, &weight(TensorType::Q6_K, "w6k2"), None);
    b.output(m1);
    b.output(m2);
    let g = b.build();
    assert_eq!(g.direct_matmul_consumer_window(n), Some(vec![m1, m2]));
    assert!(g.fused_a_is_transposed_only(n));

    // A direct View consumer is invisible to the loose #878 query (it walks
    // through the view to the Q4_K MatMul) but is not a plain-MatMul window:
    // the view itself is a direct consumer and clears the MmqCache entry when
    // it executes. That is the #1013 gap the strict K-quant map closes.
    let mut b = GraphBuilder::new();
    let x = b.input("x", [8, 2, 1, 1], DType::F32);
    let n = b.rms_norm(x, None, 1e-6);
    let view = b.split_parts(n, &[8])[0];
    let m = b.matmul(view, &weight(TensorType::Q4_K, "w4k_view"), None);
    b.output(m);
    let g = b.build();
    assert_eq!(g.direct_matmul_consumer_window(n), None);
    assert!(
        g.fused_a_is_transposed_only(n),
        "the loose query walked through the view to the Q4_K MatMul"
    );
}
