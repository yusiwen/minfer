//! #1142 gates for the per-input `positions`/`cells` i32 conversion memo.
//!
//! `CudaBackend::positions_i32` keeps one device scratch per i32 source input
//! (the 4c52802 fix: one shared scratch let `positions` and `attn_span` clobber
//! each other before a launch read them) and memoizes the conversion in
//! `pos_memo: HashMap<id, (exec_gen, pool_gen)>`. A hit returns the same scratch
//! pointer. An entry is valid only inside one execution window — `synchronize()`
//! and `retire()` advance `exec_gen` and clear the map — only at the `pool_gen`
//! it was recorded at (a scratch or prefill staging-plane allocation bumps it),
//! and only until `write_host_window` overwrites that input. Opening a capture
//! window clears the map so the conversion kernel is always recorded, and the
//! captured graph then re-reads the input from its new contents on replay.
//!
//! The gates below pin every one of those boundaries:
//!
//! - [`cuda_windowed_kv_store_positions_and_attention_span_stay_independent`]
//!   is the 4c52802 shape through the scheduler: a windowed graph where the KV
//!   store and the RoPE nodes consume `positions`, attention reads
//!   `attn_span`, and the two differ. It checks the stored K/V rows, a
//!   single-row attention output, a host attention oracle, and a positions
//!   consumer *after* the span consumer (the shared-scratch regression would
//!   make that hit read the span values).
//! - [`cuda_direct_launch_reconverts_positions_and_cells_between_steps`] runs
//!   the same backend/graph twice with changed `positions`/`cells` (graphs
//!   disabled); the second step must use the new values and match memo-off.
//! - [`positions_memo_is_invalidated_at_every_boundary`] drives
//!   `positions_i32`/`pos_memo` directly for `write_host_window`,
//!   `synchronize`, `retire` and a `pool_gen` bump.
//! - [`cuda_captured_decode_graph_records_and_replays_positions_conversions`]
//!   runs warmup → capture → replay over changed `positions`/`cells`,
//!   bit-identical to graphs disabled, with the capture and conversion counts
//!   observed.
//! - [`positions_memo_clears_when_a_capture_window_opens_and_replay_re_reads_inputs`]
//!   is the direct unit-level companion: opening a capture window drops a
//!   memoized conversion, the window records a fresh one, and a replay after
//!   the input is overwritten re-reads the new values.
//! - [`cuda_positions_memo_on_and_off_are_bitwise_identical_on_a_decode_graph`]
//!   is the differential arm on a full decode graph.
//!
//! Fixtures are deterministic (fixed LCG seeds, zeroed KV arenas) and assert
//! concrete values, not only a relation between two paths (docs/GATE-CONTRACT.md
//! rule 1): stored K/V rows, a single-row attention output equal to the stored
//! V row, scalar RoPE, and a host attention oracle.

use super::*;
use crate::graph::ops::KvcacheMeta;

// One focused shape for every fixture: two query heads, two KV heads, head dim
// 4 (the smallest CUDA accepts), an eight-element KV row and a 16-cell arena.
const N_CTX: usize = 16;
const NH: usize = 2;
const NK: usize = 2;
const HD: usize = 4;
const NKT: usize = NK * HD;
/// `1 / sqrt(HD)` for the fixed `HD = 4` fixture.
const SCALE: f32 = 0.5;
const FREQ_BASE: f32 = 10000.0;

fn next_f32(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
    ((*seed >> 8) as f32 / 8_388_608.0) - 1.0
}

fn bits(v: &[u32]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits(x)).collect()
}

/// Deterministic token-major data (`[t][head][hd]`) for an `nt`-token batch.
fn token_major(seed: u32, nt: usize, n_head: usize, hd: usize) -> Vec<f32> {
    let mut s = seed;
    (0..nt * n_head * hd).map(|_| next_f32(&mut s)).collect()
}

/// The NEOX RoPE scalar oracle, written here independently of the kernel (the
/// same formula as `tests::rope::scalar_rope`, which stays private to that
/// module).
fn scalar_rope(x: &[f32], n_head: usize, hd: usize, nt: usize, positions: &[u32]) -> Vec<f32> {
    let mut y = x.to_vec();
    let half = hd / 2;
    for t in 0..nt {
        for h in 0..n_head {
            let base = (t * n_head + h) * hd;
            for d in 0..half {
                let freq = 1.0 / FREQ_BASE.powf((2.0 * d as f32) / hd as f32);
                let theta = positions[t] as f32 * freq;
                let (cs, sn) = (theta.cos(), theta.sin());
                let (i0, i1) = (base + d, base + d + half);
                let (x0, x1) = (y[i0], y[i1]);
                y[i0] = x0 * cs - x1 * sn;
                y[i1] = x0 * sn + x1 * cs;
            }
        }
    }
    y
}

/// The attention window a host oracle computes over.
enum HostWindow<'a> {
    Span { lo: &'a [u32], hi: &'a [u32] },
    Causal { positions: &'a [u32] },
}

/// A scalar attention oracle over a dequantized f32 KV arena: `[q, k, v]` in
/// `[t][head][hd]` layout (rule 4 of the compute graph — the fixed `nt` rows of
/// `nkt` floats are the region's cells). Computed independently of the kernels
/// so a fault shared by the kernel and the memo cannot hide.
fn host_attention(
    q: &[f32],
    k_reg: &[f32],
    v_reg: &[f32],
    nh: usize,
    nk: usize,
    hd: usize,
    nt: usize,
    scale: f32,
    window: &HostWindow<'_>,
) -> Vec<f32> {
    let nkt = nk * hd;
    let gqa = nh / nk;
    let mut out = vec![0f32; nt * nh * hd];
    for t in 0..nt {
        let (row0, nkv) = match window {
            HostWindow::Causal { positions } => (0usize, positions[t] as usize + 1),
            HostWindow::Span { lo, hi } => (lo[t] as usize, (hi[t] - lo[t]) as usize),
        };
        assert!(nkv > 0, "host oracle: query {t} has an empty window");
        for h in 0..nh {
            let hk = h / gqa;
            let qoff = t * nh * hd + h * hd;
            let mut scores = Vec::with_capacity(nkv);
            let mut mx = f32::NEG_INFINITY;
            for i in 0..nkv {
                let koff = (row0 + i) * nkt + hk * hd;
                let mut d = 0f32;
                for j in 0..hd {
                    d += q[qoff + j] * k_reg[koff + j];
                }
                let s = d * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let mut w = Vec::with_capacity(nkv);
            let mut sum = 0f32;
            for s in &scores {
                let e = (*s - mx).exp();
                sum += e;
                w.push(e);
            }
            for j in 0..hd {
                let mut acc = 0f32;
                for i in 0..nkv {
                    let voff = (row0 + i) * nkt + hk * hd;
                    acc += (w[i] / sum) * v_reg[voff + j];
                }
                out[qoff + j] = acc;
            }
        }
    }
    out
}

/// Bitwise element equality, used for the memo-on/off and capture/direct arms.
fn assert_bitwise(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{name}: element {i} differs: got {g} ({:#010x}), want {w} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// Assign, allocate and zero the KV arena for one fixture graph.
///
/// `graphs` chooses the backend's CUDA Graph mode; `memo` chooses the
/// `pos_memo` test hook (`false` = every request re-converts). The KV arena is
/// zeroed on the device so any row nothing wrote, or a wrong-row read, is a
/// deterministic zero instead of stale `cudaMalloc` contents.
fn setup_alloc(graph: &mut crate::graph::ComputeGraph, graphs: bool, memo: bool) -> GraphAllocator {
    let mut alloc = GraphAllocator::new();
    assert!(alloc.enable_cuda(), "the gate needs a CUDA device");
    if graphs {
        alloc.cuda_mut().unwrap().set_graphs_enabled_for_test(true);
    } else {
        alloc.disable_graphs_for_test();
    }
    if !memo {
        alloc
            .cuda_mut()
            .unwrap()
            .set_pos_memo_enabled_for_test(false);
    }
    BackendScheduler::new().assign_backends(graph, &alloc);
    alloc.alloc_graph(graph).unwrap();
    let (k_id, v_id) = alloc.kv_pair(0).unwrap();
    let zeros = vec![0f32; N_CTX * NKT];
    let cb = alloc.cuda_mut().unwrap();
    cb.write_host(k_id, &zeros).unwrap();
    cb.write_host(v_id, &zeros).unwrap();
    alloc
}

fn push_kv_store(b: &mut GraphBuilder, k: NodeId, v: NodeId, rows: NodeId) -> NodeId {
    b.node(
        "kv_store.0",
        Op::KvcacheStore { layer: 0 },
        &[k, v, rows],
        [NKT, N_CTX, 1, 1],
        DType::F32,
        NodeMeta::Kvcache(KvcacheMeta {
            n_embd: NKT,
            n_head_kv: 0,
            row_elems: NKT,
        }),
    )
}

fn push_attn(
    b: &mut GraphBuilder,
    q: NodeId,
    kv: NodeId,
    pos: NodeId,
    window: NodeId,
    nt: usize,
    explicit_span: bool,
) -> NodeId {
    b.node(
        "attn",
        Op::Attn {
            mode: AttnMode::Gqa,
            explicit_span,
        },
        &[q, kv, pos, window],
        [NH * HD, nt, 1, 1],
        DType::F32,
        NodeMeta::Attn(AttnMeta {
            layer: 0,
            n_head: NH,
            n_head_kv: NK,
            hd: HD,
            hd_kv: HD,
            nkt: NKT,
            scale: SCALE,
        }),
    )
}

fn rope_meta(n_head: usize) -> RoPEMeta {
    RoPEMeta {
        freq_base: FREQ_BASE,
        freq_scale: 1.0,
        n_head,
        hd: HD,
        freqs: None,
    }
}

// ─── 1. the 4c52802 windowed shape through the scheduler ────────────────────

/// The exact 4c52802 failure mode: a windowed graph in which the KV store (and
/// the RoPE nodes) consume `positions`, attention reads `attn_span`, and the
/// two inputs carry different values.
///
/// The positions input is padded to `2 * nt` elements so it has the same byte
/// size as `attn_span`. A regression that shares one scratch across inputs then
/// cannot hide behind a scratch reallocation and its `pool_gen` bump: the span
/// conversion would overwrite the positions scratch in place, and the final
/// `post` RoPE node — a positions consumer after attention — would either read
/// the span values through a stale memo hit or (with the memo keyed only by
/// input id) read the right source but a clobbered scratch. Both arms are
/// asserted against the scalar oracle.
#[test]
fn cuda_windowed_kv_store_positions_and_attention_span_stay_independent() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();

    let nt = 3usize;
    // The store writes the rows `positions` names: 1, 2, 3. Attention reads the
    // spans [1,2), [1,3), [1,4) — a different encoding of the same rows: the
    // positions block is [1,2,3] while the span's lo block is [1,1,1] and its hi
    // block is [2,3,4].
    let positions = [1u32, 2, 3, 0, 0, 0];
    let pos_used = &positions[..nt];
    let rows: Vec<u32> = pos_used.to_vec();
    let span_lo = [1u32, 1, 1];
    let span_hi = [2u32, 3, 4];
    let span: Vec<u32> = span_lo.iter().chain(&span_hi).copied().collect();

    let q = token_major(0x1111_2222, nt, NH, HD);
    let k = token_major(0x3333_4444, nt, NK, HD);
    let v = token_major(0x5555_6666, nt, NK, HD);
    let w = token_major(0x7777_8888, nt, NH, HD);

    let build = || -> crate::graph::ComputeGraph {
        let mut b = GraphBuilder::new();
        // All I32 inputs first, then the F32 inputs and the CUDA ops: the
        // scheduler then sees one CPU input split followed by one CUDA split,
        // so every CUDA node runs in a single execution window.
        let pos = b.input("positions", [2 * nt, 1, 1, 1], DType::I32);
        let sp = b.input("attn_span", [2 * nt, 1, 1, 1], DType::I32);
        let q = b.input("q", [NH * HD, nt, 1, 1], DType::F32);
        let k = b.input("k", [NKT, nt, 1, 1], DType::F32);
        let v = b.input("v", [NKT, nt, 1, 1], DType::F32);
        let w = b.input("w", [NH * HD, nt, 1, 1], DType::F32);
        let qr = b.rope(q, pos, RopeStyle::NonInterleaved, rope_meta(NH));
        let kr = b.rope(k, pos, RopeStyle::NonInterleaved, rope_meta(NK));
        // The historical 4c52802 shape: the store reads `positions` as its row
        // input, while attention reads the explicit span.
        let _store = push_kv_store(&mut b, kr, v, pos);
        let load = b.kvcache_load(0, NKT, N_CTX, NK);
        let at = push_attn(&mut b, qr, load, pos, sp, nt, true);
        // A positions consumer after the span conversion: the shared-scratch
        // regression reads the span values here.
        let post = b.rope(w, pos, RopeStyle::NonInterleaved, rope_meta(NH));
        b.output(at);
        b.output(post);
        b.build()
    };

    let fixture = build();
    assert!(
        fixture.nodes.iter().any(|n| matches!(
            n.op,
            Op::Attn {
                explicit_span: true,
                ..
            }
        )),
        "the fixture must be a windowed graph (an explicit span), not the causal path"
    );
    assert!(
        fixture
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::KvcacheStore { .. })),
        "the fixture must store K/V"
    );

    // One memo-on and one memo-off run of the same graph/data.
    let run = |memo: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, u64) {
        let mut g = build();
        let mut alloc = setup_alloc(&mut g, false, memo);
        alloc.fill_input_i32(&g, "positions", &positions).unwrap();
        alloc.fill_input_i32(&g, "attn_span", &span).unwrap();
        alloc.fill_input(&g, "q", &q).unwrap();
        alloc.fill_input(&g, "k", &k).unwrap();
        alloc.fill_input(&g, "v", &v).unwrap();
        alloc.fill_input(&g, "w", &w).unwrap();
        BackendScheduler::new().execute(&g, &mut alloc).unwrap();
        assert_eq!(g.outputs.len(), 2, "attn and post outputs");
        let attn_out = alloc.copy_to_cpu(g.outputs[0]).unwrap();
        let post_out = alloc.copy_to_cpu(g.outputs[1]).unwrap();
        let (k_id, v_id) = alloc.kv_pair(0).unwrap();
        let cb = alloc.cuda_mut().unwrap();
        let k_reg = cb.copy_to_host(k_id).unwrap();
        let v_reg = cb.copy_to_host(v_id).unwrap();
        let count = cb.pos_conversion_count_for_test();
        (attn_out, post_out, k_reg, v_reg, count)
    };

    let (attn_on, post_on, k_on, v_on, count_on) = run(true);
    let (attn_off, post_off, k_off, v_off, count_off) = run(false);

    // Absolute value arms: the rows the store wrote, and only those rows.
    let mut want_k = vec![0f32; N_CTX * NKT];
    let mut want_v = vec![0f32; N_CTX * NKT];
    for t in 0..nt {
        let row = rows[t] as usize;
        let k_row = scalar_rope(&k[t * NKT..(t + 1) * NKT], NK, HD, 1, &[pos_used[t]]);
        let v_row = &v[t * NKT..(t + 1) * NKT];
        want_k[row * NKT..(row + 1) * NKT].copy_from_slice(&k_row);
        want_v[row * NKT..(row + 1) * NKT].copy_from_slice(v_row);
        // The span's lo value for this query is not the query's position, so a
        // store that read the span instead of positions would land elsewhere.
        if t > 0 {
            let clobbered = scalar_rope(&k[t * NKT..(t + 1) * NKT], NK, HD, 1, &[span_lo[t]]);
            assert!(
                k_row
                    .iter()
                    .zip(&clobbered)
                    .any(|(a, b)| (a - b).abs() > 1e-3),
                "the fixture cannot distinguish position {} from span lo {}",
                pos_used[t],
                span_lo[t]
            );
        }
    }
    for row in 0..N_CTX {
        let got_k = &k_on[row * NKT..(row + 1) * NKT];
        let got_v = &v_on[row * NKT..(row + 1) * NKT];
        if rows.contains(&(row as u32)) {
            assert_close(
                &format!("KV K row {row}"),
                got_k,
                &want_k[row * NKT..(row + 1) * NKT],
                1e-5,
            );
            // f32 store is a plain copy, so V must be bit-identical.
            assert_bitwise(
                &format!("KV V row {row}"),
                got_v,
                &want_v[row * NKT..(row + 1) * NKT],
            );
        } else {
            assert!(
                got_k.iter().all(|x| x.to_bits() == 0),
                "KV K row {row} was never written but is not zero: {got_k:?}"
            );
            assert!(
                got_v.iter().all(|x| x.to_bits() == 0),
                "KV V row {row} was never written but is not zero: {got_v:?}"
            );
        }
    }

    // The positions consumer after attention must still see `positions`, not
    // the span values the same execution window converted in between.
    let want_post = scalar_rope(&w, NH, HD, nt, pos_used);
    assert_close("post-attention positions rope", &post_on, &want_post, 1e-5);
    let span_as_positions = [1u32, 1, 1];
    let clobbered_post = scalar_rope(&w, NH, HD, nt, &span_as_positions);
    assert!(
        want_post
            .iter()
            .zip(&clobbered_post)
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "the post-attention fixture cannot distinguish positions from span lo"
    );

    // The full attention output against the independent host oracle.
    let q_roped = scalar_rope(&q, NH, HD, nt, pos_used);
    let want_attn = host_attention(
        &q_roped,
        &want_k,
        &want_v,
        NH,
        NK,
        HD,
        nt,
        SCALE,
        &HostWindow::Span {
            lo: &span_lo,
            hi: &span_hi,
        },
    );
    assert_close(
        "windowed attention vs host oracle",
        &attn_on,
        &want_attn,
        1e-4,
    );
    // Query 0's span is the single row 1: softmax over one key is 1.0, so its
    // output is exactly that row's V, bit for bit.
    let row0 = rows[0] as usize * NKT;
    assert_bitwise(
        "query 0 single-row attention output",
        &attn_on[..NH * HD],
        &want_v[row0..row0 + NH * HD],
    );
    assert!(
        attn_on.iter().any(|x| x.abs() > 1e-3),
        "the attention output is all zero; the comparison would be vacuous"
    );

    // Differential arm: memo-on and memo-off are bit-identical.
    assert_bitwise("memo-on vs memo-off attention", &attn_on, &attn_off);
    assert_bitwise("memo-on vs memo-off post rope", &post_on, &post_off);
    assert_bitwise("memo-on vs memo-off K region", &k_on, &k_off);
    assert_bitwise("memo-on vs memo-off V region", &v_on, &v_off);

    // Conversion counts. Memo-on launches three conversions: `positions` at the
    // first RoPE (reused by the second RoPE and the KV store), `attn_span` at
    // attention, and `positions` again at the post-attention RoPE (whose memo
    // entry is stale because the span scratch allocation bumped pool_gen).
    // Memo-off converts at all five consumers (four `positions`, one span).
    assert_eq!(
        count_on, 3,
        "memo-on conversion count (positions, span, post-attention positions)"
    );
    assert_eq!(
        count_off, 5,
        "memo-off conversion count (q-rope, k-rope, store, attention span, post rope)"
    );
    assert!(
        count_on < count_off,
        "the memo must save conversions: on={count_on} vs off={count_off}"
    );
}

// ─── 2. direct-launch steps with changed positions/cells ────────────────────

struct DecodeData {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn decode_data(seed: u32) -> DecodeData {
    let mut s = 0x9e37_79b9u32 ^ seed.wrapping_mul(0x85eb_ca6b);
    let q = (0..NH * HD).map(|_| next_f32(&mut s)).collect();
    let k = (0..NKT).map(|_| next_f32(&mut s)).collect();
    let v = (0..NKT).map(|_| next_f32(&mut s)).collect();
    DecodeData { q, k, v }
}

/// A windowed decode-shaped graph (`nt = 1`) where `positions` only drives
/// RoPE, `cells` names the row the KV store writes, and `attn_span` names the
/// rows attention reads. All three i32 inputs are distinct values.
fn build_windowed_decode_graph() -> crate::graph::ComputeGraph {
    let mut b = GraphBuilder::new();
    let pos = b.input("positions", [1, 1, 1, 1], DType::I32);
    let cells = b.input("cells", [1, 1, 1, 1], DType::I32);
    let sp = b.input("attn_span", [2, 1, 1, 1], DType::I32);
    let q = b.input("q", [NH * HD, 1, 1, 1], DType::F32);
    let k = b.input("k", [NKT, 1, 1, 1], DType::F32);
    let v = b.input("v", [NKT, 1, 1, 1], DType::F32);
    let qr = b.rope(q, pos, RopeStyle::NonInterleaved, rope_meta(NH));
    let kr = b.rope(k, pos, RopeStyle::NonInterleaved, rope_meta(NK));
    let _store = push_kv_store(&mut b, kr, v, cells);
    let load = b.kvcache_load(0, NKT, N_CTX, NK);
    let at = push_attn(&mut b, qr, load, pos, sp, 1, true);
    b.output(at);
    b.build()
}

fn run_windowed_decode_step(
    alloc: &mut GraphAllocator,
    g: &crate::graph::ComputeGraph,
    pos: u32,
    cell: u32,
    span: &[u32],
    d: &DecodeData,
) -> (Vec<f32>, u64, Vec<f32>, Vec<f32>) {
    alloc.fill_input_i32(g, "positions", &[pos]).unwrap();
    alloc.fill_input_i32(g, "cells", &[cell]).unwrap();
    alloc.fill_input_i32(g, "attn_span", span).unwrap();
    alloc.fill_input(g, "q", &d.q).unwrap();
    alloc.fill_input(g, "k", &d.k).unwrap();
    alloc.fill_input(g, "v", &d.v).unwrap();
    BackendScheduler::new().execute(g, alloc).unwrap();
    let out = alloc.copy_to_cpu(g.outputs[0]).unwrap();
    let (k_id, v_id) = alloc.kv_pair(0).unwrap();
    let cb = alloc.cuda_mut().unwrap();
    let k = cb.copy_to_host(k_id).unwrap();
    let v = cb.copy_to_host(v_id).unwrap();
    (out, cb.pos_conversion_count_for_test(), k, v)
}

/// Direct launches (graphs disabled) of one backend/graph across two steps with
/// **changed** `positions` and `cells`: the second step must use the new
/// positions in RoPE and in the store row, read the span rows it names, and
/// match the memo-off run bitwise.
///
/// Step 0 writes row 1 at position 5; step 1 writes row 2 at position 7 and
/// reads the two-row span `[1, 3)`. A stale memo hit from step 0 would rope
/// step 1 with position 5 and write the wrong K row.
#[test]
fn cuda_direct_launch_reconverts_positions_and_cells_between_steps() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();

    // (positions, cells, span, LCG seed) per step.
    let steps: [(u32, u32, [u32; 2], u32); 2] = [(5, 1, [1, 2], 10), (7, 2, [1, 3], 11)];

    let mut g_on = build_windowed_decode_graph();
    let mut g_off = build_windowed_decode_graph();
    let mut on = setup_alloc(&mut g_on, false, true);
    let mut off = setup_alloc(&mut g_off, false, false);

    let mut want_k = vec![0f32; N_CTX * NKT];
    let mut want_v = vec![0f32; N_CTX * NKT];
    let mut prev_on: Option<Vec<f32>> = None;
    let mut last_count_on = 0u64;
    let mut last_count_off = 0u64;
    let mut stale_visible = false;

    for (step, &(pos, cell, span, seed)) in steps.iter().enumerate() {
        let d = decode_data(seed);
        let (out_on, count_on, k_on, v_on) =
            run_windowed_decode_step(&mut on, &g_on, pos, cell, &span, &d);
        let (out_off, count_off, k_off, v_off) =
            run_windowed_decode_step(&mut off, &g_off, pos, cell, &span, &d);

        // Differential: memo-on and memo-off agree bit for bit.
        assert_bitwise(
            &format!("step {step}: attention on vs off"),
            &out_on,
            &out_off,
        );
        assert_bitwise(&format!("step {step}: K region on vs off"), &k_on, &k_off);
        assert_bitwise(&format!("step {step}: V region on vs off"), &v_on, &v_off);

        // Absolute arm: the row this step wrote, with K roped at the *new*
        // position and V copied verbatim; earlier rows must still be intact.
        let k_row = scalar_rope(&d.k, NK, HD, 1, &[pos]);
        let row = cell as usize * NKT;
        want_k[row..row + NKT].copy_from_slice(&k_row);
        want_v[row..row + NKT].copy_from_slice(&d.v);
        if step > 0 {
            // A stale memo hit would rope this step's K with the previous
            // step's position; the two must be distinguishable.
            let stale_row = scalar_rope(&d.k, NK, HD, 1, &[steps[step - 1].0]);
            assert!(
                k_row
                    .iter()
                    .zip(&stale_row)
                    .any(|(a, b)| (a - b).abs() > 1e-3),
                "the fixture cannot tell position {pos} from the earlier position {}",
                steps[step - 1].0
            );
            stale_visible = true;
        }
        for r in 0..N_CTX {
            assert_close(
                &format!("step {step}: KV K row {r}"),
                &k_on[r * NKT..(r + 1) * NKT],
                &want_k[r * NKT..(r + 1) * NKT],
                1e-5,
            );
            assert_bitwise(
                &format!("step {step}: KV V row {r}"),
                &v_on[r * NKT..(r + 1) * NKT],
                &want_v[r * NKT..(r + 1) * NKT],
            );
        }

        // Host attention oracle: q roped at `pos`, over the rows written so far
        // at the cells the store named, clipped to this step's span.
        let q_roped = scalar_rope(&d.q, NH, HD, 1, &[pos]);
        let lo = [span[0]];
        let hi = [span[1]];
        let want_attn = host_attention(
            &q_roped,
            &want_k,
            &want_v,
            NH,
            NK,
            HD,
            1,
            SCALE,
            &HostWindow::Span { lo: &lo, hi: &hi },
        );
        assert_close(
            &format!("step {step}: attention vs host oracle"),
            &out_on,
            &want_attn,
            1e-4,
        );
        if step == 0 {
            // Step 0's span is the single row 1: the output is exactly its V row.
            let v_row = cell as usize * NKT;
            assert_bitwise(
                "step 0 single-row attention output",
                &out_on,
                &want_v[v_row..v_row + NKT],
            );
        } else if let Some(prev) = prev_on.as_ref() {
            assert!(
                out_on
                    .iter()
                    .zip(prev)
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                "step {step}: the output did not change with the new positions/cells"
            );
        }
        assert!(
            out_on.iter().any(|x| x.abs() > 1e-3),
            "step {step}: attention output is all zero"
        );
        prev_on = Some(out_on.clone());

        // Conversion count behaviour. Memo-on: one positions conversion (hit by
        // the second RoPE), one cells conversion, one span conversion = 3 per
        // step. Memo-off: every consumer converts = 4 per step.
        let delta_on = count_on - last_count_on;
        let delta_off = count_off - last_count_off;
        assert_eq!(
            delta_on, 3,
            "step {step}: memo-on must convert positions, cells and span once each"
        );
        assert_eq!(
            delta_off, 4,
            "step {step}: memo-off must convert at all four consumers"
        );
        assert_eq!(
            count_on,
            3 * (step as u64 + 1),
            "step {step}: cumulative memo-on conversions"
        );
        assert_eq!(
            count_off,
            4 * (step as u64 + 1),
            "step {step}: cumulative memo-off conversions"
        );
        last_count_on = count_on;
        last_count_off = count_off;
    }
    assert!(
        stale_visible,
        "the fixture must exercise a changed position"
    );
    assert_eq!(last_count_on, 6, "memo-on total over two steps");
    assert_eq!(last_count_off, 8, "memo-off total over two steps");
    // Neither run captured graphs: the direct-launch path was exercised.
    assert_eq!(on.cuda_mut().unwrap().captured_count(), 0);
    assert_eq!(off.cuda_mut().unwrap().captured_count(), 0);
}

// ─── 3. direct unit-level boundary invalidation ─────────────────────────────

fn build_rope_probe(nt: usize) -> (crate::graph::ComputeGraph, NodeId) {
    let mut b = GraphBuilder::new();
    let x = b.input("x", [HD, nt, 1, 1], DType::F32);
    let p = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let r = b.rope(x, p, RopeStyle::NonInterleaved, rope_meta(1));
    b.output(r);
    (b.build(), r)
}

/// Every boundary that must invalidate a memoized positions conversion:
/// `write_host_window` (partial, non-zero offset), `synchronize()`, `retire()`,
/// a `pool_gen` bump from allocating another buffer, and a `pool_gen` bump from
/// another input's scratch growth. The rope probe turns each fresh conversion
/// into an observable value (scalar RoPE), so "re-converted" is not just a
/// counter delta.
#[test]
fn positions_memo_is_invalidated_at_every_boundary() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();

    let nt = 4usize;
    let (g, rope_node) = build_rope_probe(nt);
    let x: Vec<f32> = (0..nt * HD).map(|i| (i as f32) * 0.25 - 1.5).collect();
    let x_id = cb.alloc_buffer(x.len());
    let out_id = cb.alloc_buffer(x.len());
    let p_id = cb.alloc_buffer(nt);
    cb.write_host(x_id, &x).unwrap();
    cb.write_host(p_id, &bits(&[2, 3, 4, 5])).unwrap();

    let run_rope = |cb: &mut CudaBackend, p_id: usize| -> Vec<f32> {
        cb.exec_ids(&g.nodes[rope_node], &[x_id, p_id], out_id, None)
            .unwrap();
        cb.copy_to_host(out_id).unwrap()
    };

    // (1) First consumer: one conversion, one new scratch (a pool_gen bump).
    // A second consumer in the same window hits and reuses the pointer.
    assert_eq!(cb.pos_conversion_count_for_test(), 0);
    let out0 = run_rope(&mut cb, p_id);
    assert_close(
        "initial rope",
        &out0,
        &scalar_rope(&x, 1, HD, nt, &[2, 3, 4, 5]),
        1e-5,
    );
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        1,
        "the first consumer launches exactly one conversion"
    );
    let ptr0 = cb.positions_i32(p_id).unwrap();
    let ptr1 = cb.positions_i32(p_id).unwrap();
    assert_eq!(ptr0, ptr1, "a memo hit returns the same scratch pointer");
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        1,
        "a second consumer in the same window launches nothing"
    );
    assert!(
        cb.pos_memo.contains_key(&p_id),
        "the window memo entry must exist after a conversion"
    );

    // (2) write_host_window to the input (here at offset 1) drops the entry.
    let before = cb.pos_conversion_count_for_test();
    cb.write_host_window(p_id, 1, &bits(&[9])).unwrap();
    assert!(
        !cb.pos_memo.contains_key(&p_id),
        "write_host_window must drop the input's memo entry"
    );
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before,
        "the write itself launches no conversion"
    );
    let out1 = run_rope(&mut cb, p_id);
    let want1 = scalar_rope(&x, 1, HD, nt, &[2, 9, 4, 5]);
    assert_close("rope after write_host_window", &out1, &want1, 1e-5);
    assert!(
        out1.iter().zip(&out0).any(|(a, b)| (a - b).abs() > 1e-3),
        "the new positions must change the rope result; a stale hit would be invisible otherwise"
    );
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "the next consumer re-converts after write_host_window"
    );

    // (3) synchronize() advances exec_gen and clears the memo.
    let before = cb.pos_conversion_count_for_test();
    let gen = cb.exec_gen;
    cb.synchronize();
    assert_eq!(
        cb.exec_gen,
        gen.wrapping_add(1),
        "synchronize must advance the execution-window generation"
    );
    assert!(
        !cb.pos_memo.contains_key(&p_id),
        "synchronize must clear the positions memo"
    );
    let _ = cb.positions_i32(p_id).unwrap();
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "the next consumer after synchronize re-converts"
    );
    let _ = cb.positions_i32(p_id).unwrap();
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "the new window memoizes again"
    );

    // (4) retire() is the non-blocking split-boundary twin of synchronize().
    let before = cb.pos_conversion_count_for_test();
    let gen = cb.exec_gen;
    cb.retire();
    assert_eq!(
        cb.exec_gen,
        gen.wrapping_add(1),
        "retire must advance the execution-window generation"
    );
    assert!(
        !cb.pos_memo.contains_key(&p_id),
        "retire must clear the positions memo"
    );
    let _ = cb.positions_i32(p_id).unwrap();
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "the next consumer after retire re-converts"
    );

    // (5) A pool_gen bump from allocating any buffer between two consumers
    // invalidates the hit while the scratch itself is reused.
    let before = cb.pos_conversion_count_for_test();
    let ptr = cb.positions_i32(p_id).unwrap();
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before,
        "sanity: the request before the allocation is a hit"
    );
    let pool_gen = cb.pool_gen;
    let _extra = cb.alloc_buffer(8);
    assert_ne!(cb.pool_gen, pool_gen, "allocating a buffer bumps pool_gen");
    let ptr2 = cb.positions_i32(p_id).unwrap();
    assert_eq!(
        ptr2, ptr,
        "the input's scratch pointer is reused across the pool_gen bump"
    );
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "a pool_gen bump between consumers invalidates the memo hit"
    );

    // (6) Another input's first conversion allocates its own scratch and also
    // bumps pool_gen, invalidating this input's entry recorded before it.
    let big_id = cb.alloc_buffer(16);
    cb.write_host(big_id, &bits(&(0..16u32).collect::<Vec<u32>>()))
        .unwrap();
    let _ = cb.positions_i32(p_id).unwrap(); // hit at the current pool_gen
    let before = cb.pos_conversion_count_for_test();
    let _ = cb.positions_i32(big_id).unwrap(); // allocates big_id's scratch
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "the new input converts once"
    );
    let _ = cb.positions_i32(p_id).unwrap();
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 2,
        "another input's scratch allocation bumps pool_gen and invalidates the hit"
    );
    // The rope still sees the right values after those bumps.
    let out2 = run_rope(&mut cb, p_id);
    assert_close("rope after pool_gen bumps", &out2, &want1, 1e-5);
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 2,
        "the rope hit the fresh memo entry"
    );

    // (7) write_host is write_host_window at offset 0: a full overwrite
    // invalidates too, and the next consumer sees the new positions.
    let count = cb.pos_conversion_count_for_test();
    cb.write_host(p_id, &bits(&[0, 1, 2, 3])).unwrap();
    assert!(
        !cb.pos_memo.contains_key(&p_id),
        "write_host must drop the memo entry"
    );
    let out3 = run_rope(&mut cb, p_id);
    assert_close(
        "rope after write_host",
        &out3,
        &scalar_rope(&x, 1, HD, nt, &[0, 1, 2, 3]),
        1e-5,
    );
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        count + 1,
        "the next consumer re-converts after write_host"
    );
}

// ─── 4 + 5. decode-shaped causal graph: capture/replay and differential ─────

/// A decode-shaped causal graph (`nt = 1`): `positions` drives RoPE and the
/// causal bound, `cells` is the row the KV store writes, and `attn_span` is
/// present because the attention op's contract always carries it (a causal
/// node ignores it on CUDA).
fn build_decode_causal_graph() -> crate::graph::ComputeGraph {
    let mut b = GraphBuilder::new();
    let pos = b.input("positions", [1, 1, 1, 1], DType::I32);
    let cells = b.input("cells", [1, 1, 1, 1], DType::I32);
    let sp = b.input("attn_span", [2, 1, 1, 1], DType::I32);
    let q = b.input("q", [NH * HD, 1, 1, 1], DType::F32);
    let k = b.input("k", [NKT, 1, 1, 1], DType::F32);
    let v = b.input("v", [NKT, 1, 1, 1], DType::F32);
    let qr = b.rope(q, pos, RopeStyle::NonInterleaved, rope_meta(NH));
    let kr = b.rope(k, pos, RopeStyle::NonInterleaved, rope_meta(NK));
    let _store = push_kv_store(&mut b, kr, v, cells);
    let load = b.kvcache_load(0, NKT, N_CTX, NK);
    let at = push_attn(&mut b, qr, load, pos, sp, 1, false);
    b.output(at);
    b.build()
}

fn run_decode_causal_step(
    alloc: &mut GraphAllocator,
    g: &crate::graph::ComputeGraph,
    step: u32,
    d: &DecodeData,
) -> (Vec<f32>, u64, Vec<f32>, Vec<f32>) {
    // The causal window is implicit in `positions`; the span input still has an
    // in-bounds causal value so the allocator's span validation accepts it.
    let span = [0u32, step + 1];
    alloc.fill_input_i32(g, "positions", &[step]).unwrap();
    alloc.fill_input_i32(g, "cells", &[step]).unwrap();
    alloc.fill_input_i32(g, "attn_span", &span).unwrap();
    alloc.fill_input(g, "q", &d.q).unwrap();
    alloc.fill_input(g, "k", &d.k).unwrap();
    alloc.fill_input(g, "v", &d.v).unwrap();
    BackendScheduler::new().execute(g, alloc).unwrap();
    let out = alloc.copy_to_cpu(g.outputs[0]).unwrap();
    let (k_id, v_id) = alloc.kv_pair(0).unwrap();
    let cb = alloc.cuda_mut().unwrap();
    let k = cb.copy_to_host(k_id).unwrap();
    let v = cb.copy_to_host(v_id).unwrap();
    (out, cb.pos_conversion_count_for_test(), k, v)
}

/// Host reference for the decode causal graph at the last step in `steps`: K/V
/// rows were written at cells `0..steps.len()` with positions `= cell`, both by
/// a RoPE at that position, and the query attends to `[0, step + 1)`.
fn decode_causal_reference(steps: &[DecodeData]) -> Vec<f32> {
    let s = steps.len() - 1;
    let mut k_reg = vec![0f32; N_CTX * NKT];
    let mut v_reg = vec![0f32; N_CTX * NKT];
    for (t, d) in steps.iter().enumerate() {
        let row = t * NKT;
        k_reg[row..row + NKT].copy_from_slice(&scalar_rope(&d.k, NK, HD, 1, &[t as u32]));
        v_reg[row..row + NKT].copy_from_slice(&d.v);
    }
    let q_roped = scalar_rope(&steps[s].q, NH, HD, 1, &[s as u32]);
    let positions = [s as u32];
    host_attention(
        &q_roped,
        &k_reg,
        &v_reg,
        NH,
        NK,
        HD,
        1,
        SCALE,
        &HostWindow::Causal {
            positions: &positions,
        },
    )
}

/// Warmup → capture → replay parity on a decode-shaped graph, with conversion
/// counts proving the captured graph records the conversion kernels and replays
/// them instead of calling `positions_i32`.
///
/// The direct-launch reference (`graphs = false`) must be bit-identical at
/// every step, including the replay steps whose `positions`/`cells` changed
/// after capture, so the captured graph is shown to re-read its inputs. Both
/// paths are also checked against the host attention oracle, accumulated KV
/// rows, and the exact single-row V output of step 0.
#[test]
fn cuda_captured_decode_graph_records_and_replays_positions_conversions() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();

    let mut g_cap = build_decode_causal_graph();
    let mut g_ref = build_decode_causal_graph();
    let mut cap = setup_alloc(&mut g_cap, true, true);
    let mut refa = setup_alloc(&mut g_ref, false, true);

    // Pin the default 3-execution protocol (two direct warmups, then capture) so
    // the gate does not depend on `MINFER_TEST_CAPTURE_WARMUP`: that seam exists
    // for the #218 smem-opt-in mutation, and a first-execution capture window
    // would contain the attention partial buffer's first cudaMalloc.
    cap.cuda_mut().unwrap().capture_warmup = 3;
    let warmup = cap.cuda_mut().unwrap().capture_warmup as usize;
    assert!(warmup >= 1, "capture warmup must be at least one execution");
    let capture_step = warmup - 1;
    let total_steps = warmup + 3; // at least three replay steps

    let steps: Vec<DecodeData> = (0..total_steps as u32).map(decode_data).collect();
    let mut prev_cap: Option<Vec<f32>> = None;
    let mut cap_count = 0u64;
    let mut ref_count = 0u64;

    for (s, d) in steps.iter().enumerate() {
        let step = s as u32;
        let (out_cap, c_cap, k_cap, v_cap) = run_decode_causal_step(&mut cap, &g_cap, step, d);
        let (out_ref, c_ref, k_ref, v_ref) = run_decode_causal_step(&mut refa, &g_ref, step, d);

        // (a) Capture/replay parity with direct launches, bit for bit.
        assert_bitwise(
            &format!("step {s}: capture vs direct output"),
            &out_cap,
            &out_ref,
        );
        assert_bitwise(
            &format!("step {s}: capture vs direct K region"),
            &k_cap,
            &k_ref,
        );
        assert_bitwise(
            &format!("step {s}: capture vs direct V region"),
            &v_cap,
            &v_ref,
        );

        // (b) Absolute arm: host oracle, accumulated KV rows, and step 0's
        // single-row window output equal to V row 0.
        assert_close(
            &format!("step {s}: decode attention vs host oracle"),
            &out_cap,
            &decode_causal_reference(&steps[..=s]),
            1e-4,
        );
        for t in 0..=s {
            let row = t * NKT;
            let want_k = scalar_rope(&steps[t].k, NK, HD, 1, &[t as u32]);
            assert_close(
                &format!("step {s}: K row {t}"),
                &k_cap[row..row + NKT],
                &want_k,
                1e-5,
            );
            assert_bitwise(
                &format!("step {s}: V row {t}"),
                &v_cap[row..row + NKT],
                &steps[t].v,
            );
        }
        for row in (s + 1)..N_CTX {
            assert!(
                k_cap[row * NKT..(row + 1) * NKT]
                    .iter()
                    .all(|x| x.to_bits() == 0),
                "step {s}: unwritten K row {row} is not zero"
            );
            assert!(
                v_cap[row * NKT..(row + 1) * NKT]
                    .iter()
                    .all(|x| x.to_bits() == 0),
                "step {s}: unwritten V row {row} is not zero"
            );
        }
        if s == 0 {
            assert_bitwise("step 0 single-row attention output", &out_cap, &steps[0].v);
        }
        assert!(
            out_cap.iter().any(|x| x.abs() > 1e-3),
            "step {s}: attention output is all zero"
        );

        // (c) Replay must re-read the changed inputs: every step's output must
        // differ from the previous step's.
        if let Some(prev) = prev_cap.as_ref() {
            assert!(
                out_cap
                    .iter()
                    .zip(prev)
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                "step {s}: output did not change with the new positions/cells (replay \
                 read stale data)"
            );
        }
        prev_cap = Some(out_cap);

        // (d) Conversion counts. The direct-launch path converts 3 times on the
        // first step (the first `positions` conversion, the first `cells`
        // conversion whose scratch allocation bumps pool_gen, and the attention
        // re-conversion that follows) and 2 times per later step. The capture
        // path matches that up to and including the capture step, then replays
        // add zero conversions.
        let expect_ref = if s == 0 { 3 } else { 2 };
        assert_eq!(
            c_ref - ref_count,
            expect_ref,
            "step {s}: direct-launch conversion delta"
        );
        let cap_delta = c_cap - cap_count;
        if s < capture_step {
            assert_eq!(
                cap_delta,
                c_ref - ref_count,
                "step {s}: pre-capture direct execution must convert like the reference"
            );
            assert_eq!(
                cap.cuda_mut().unwrap().captured_count(),
                0,
                "step {s}: no graph may be captured before the warmup completes"
            );
        } else if s == capture_step {
            assert_eq!(
                cap_delta,
                c_ref - ref_count,
                "step {s}: the capture window records the same conversions as a direct launch"
            );
            assert_eq!(
                cap.cuda_mut().unwrap().captured_count(),
                1,
                "step {s}: the capture step must close into one cached graph"
            );
        } else {
            assert_eq!(
                cap_delta, 0,
                "step {s}: a replayed graph must not call positions_i32 or launch a conversion"
            );
            assert_eq!(
                cap.cuda_mut().unwrap().captured_count(),
                1,
                "step {s}: exactly one cached graph across replays"
            );
        }
        cap_count = c_cap;
        ref_count = c_ref;
    }

    assert_eq!(
        cap.cuda_mut().unwrap().captured_count(),
        1,
        "the decode split must be captured exactly once"
    );
    assert_eq!(
        refa.cuda_mut().unwrap().captured_count(),
        0,
        "the direct-launch reference must never capture"
    );
    assert_eq!(
        g_cap.capture_nt_hint(),
        None,
        "the fixture must be decode-shaped (no matmul) so capture is enabled"
    );
    assert_eq!(
        ref_count,
        3 + 2 * (total_steps as u64 - 1),
        "direct-launch total conversions across all steps"
    );
    assert_eq!(
        cap_count,
        3 + 2 * (warmup as u64 - 1),
        "capture path total: warmup+capture conversions, then zero for every replay"
    );
    assert!(
        cap_count < ref_count,
        "replay must save conversions: cap={cap_count} vs direct={ref_count}"
    );
}

/// The capture-window boundary itself, driven directly: a conversion memoized
/// before the window must be dropped when the window opens, the conversion must
/// be recorded inside the window, and a replay after the input is overwritten
/// must re-run that recorded conversion and read the new values.
///
/// This is the direct companion to the scheduler capture gate above: the
/// scheduler path would also drop the entry at the CPU→CUDA staging write and at
/// the previous step's `synchronize`, so only a direct drive shows that the
/// capture-open clear is load-bearing.
#[test]
fn positions_memo_clears_when_a_capture_window_opens_and_replay_re_reads_inputs() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    cb.set_graphs_enabled_for_test(true);
    cb.capture_warmup = 3;

    let nt = 4usize;
    let (g, rope_node) = build_rope_probe(nt);
    let x: Vec<f32> = (0..nt * HD).map(|i| (i as f32) * 0.25 - 1.5).collect();
    let x_id = cb.alloc_buffer(x.len());
    let out_id = cb.alloc_buffer(x.len());
    let p_id = cb.alloc_buffer(nt);
    cb.write_host(x_id, &x).unwrap();
    let pos0 = [2u32, 3, 4, 5];
    let pos1 = [7u32, 1, 6, 0];
    cb.write_host(p_id, &bits(&pos0)).unwrap();

    // One direct launch first: it warms the rope/conversion kernels and leaves a
    // live memo entry for this input in the current execution window.
    cb.exec_ids(&g.nodes[rope_node], &[x_id, p_id], out_id, None)
        .unwrap();
    assert_close(
        "warm rope",
        &cb.copy_to_host(out_id).unwrap(),
        &scalar_rope(&x, 1, HD, nt, &pos0),
        1e-5,
    );
    assert_eq!(cb.pos_conversion_count_for_test(), 1);
    assert!(
        cb.pos_memo.contains_key(&p_id),
        "the warm launch must leave a memo entry for the direct step to clear"
    );

    // Three executions of the same (uid, range): the third opens the capture
    // window. Opening it must advance the generation and drop the direct-warmup
    // memo entry.
    let range = (0usize, 1usize);
    assert!(!cb.graph_replay_step(7, range, None));
    assert!(!cb.graph_replay_step(7, range, None));
    assert!(cb.capturing.is_none(), "two warmups must not open a window");
    assert!(!cb.graph_replay_step(7, range, None));
    assert!(
        cb.capturing.is_some(),
        "the third execution opens the capture window"
    );
    assert!(
        !cb.pos_memo.contains_key(&p_id),
        "opening a capture window must clear the positions memo so the conversion is recorded"
    );

    // Record one rope node inside the window: the conversion must launch (and be
    // recorded) rather than hit the dropped entry.
    let before = cb.pos_conversion_count_for_test();
    cb.exec_ids(&g.nodes[rope_node], &[x_id, p_id], out_id, None)
        .unwrap();
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before + 1,
        "the capture window must record a conversion, not reuse the dropped memo entry"
    );

    // Close the window (instantiates, launches once, caches the exec).
    cb.synchronize();
    assert_eq!(
        cb.captured_count(),
        1,
        "the window must close into one cached graph"
    );

    // Overwrite the input and replay: the recorded conversion re-reads the new
    // values, so the rope output is the new-positions one.
    let old_out = scalar_rope(&x, 1, HD, nt, &pos0);
    cb.write_host(p_id, &bits(&pos1)).unwrap();
    let before_replay = cb.pos_conversion_count_for_test();
    assert!(
        cb.graph_replay_step(7, range, None),
        "the captured graph must replay"
    );
    assert_eq!(
        cb.pos_conversion_count_for_test(),
        before_replay,
        "a replay must not call positions_i32"
    );
    let got = cb.copy_to_host(out_id).unwrap();
    assert_close(
        "replayed rope reads the changed positions",
        &got,
        &scalar_rope(&x, 1, HD, nt, &pos1),
        1e-5,
    );
    assert!(
        got.iter()
            .zip(&old_out)
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "the replay output must differ from the warm output; a stale scratch would be invisible otherwise"
    );
}

/// Differential arm on a full decode graph: memo-on and memo-off produce
/// bit-identical outputs and KV regions at every step, and the memo-on path
/// converts fewer times (exactly 3, 2, 2, 2 versus 4 per step).
#[test]
fn cuda_positions_memo_on_and_off_are_bitwise_identical_on_a_decode_graph() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();

    let mut g_on = build_decode_causal_graph();
    let mut g_off = build_decode_causal_graph();
    let mut on = setup_alloc(&mut g_on, false, true);
    let mut off = setup_alloc(&mut g_off, false, false);

    let steps: Vec<DecodeData> = (0..4u32).map(decode_data).collect();
    let mut prev_on: Option<Vec<f32>> = None;
    let mut count_on = 0u64;
    let mut count_off = 0u64;

    for (s, d) in steps.iter().enumerate() {
        let (out_on, c_on, k_on, v_on) = run_decode_causal_step(&mut on, &g_on, s as u32, d);
        let (out_off, c_off, k_off, v_off) = run_decode_causal_step(&mut off, &g_off, s as u32, d);

        // Bitwise differential on the output and on the whole KV arena.
        assert_bitwise(
            &format!("step {s}: memo-on vs memo-off attention"),
            &out_on,
            &out_off,
        );
        assert_bitwise(
            &format!("step {s}: memo-on vs memo-off K region"),
            &k_on,
            &k_off,
        );
        assert_bitwise(
            &format!("step {s}: memo-on vs memo-off V region"),
            &v_on,
            &v_off,
        );

        // Absolute arm: host oracle and the rows this decode has written.
        assert_close(
            &format!("step {s}: decode attention vs host oracle"),
            &out_on,
            &decode_causal_reference(&steps[..=s]),
            1e-4,
        );
        for t in 0..=s {
            let row = t * NKT;
            assert_close(
                &format!("step {s}: K row {t}"),
                &k_on[row..row + NKT],
                &scalar_rope(&steps[t].k, NK, HD, 1, &[t as u32]),
                1e-5,
            );
            assert_bitwise(
                &format!("step {s}: V row {t}"),
                &v_on[row..row + NKT],
                &steps[t].v,
            );
        }
        if s == 0 {
            assert_bitwise("step 0 single-row attention output", &out_on, &steps[0].v);
        }
        if let Some(prev) = prev_on.as_ref() {
            assert!(
                out_on
                    .iter()
                    .zip(prev)
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                "step {s}: the output did not change with the new positions/cells"
            );
        }
        prev_on = Some(out_on);

        // Conversion counts: memo-on 3 on the first forward, then 2 per step
        // (positions + cells); memo-off re-converts at all four consumers.
        let delta_on = c_on - count_on;
        let delta_off = c_off - count_off;
        assert_eq!(
            delta_on,
            if s == 0 { 3 } else { 2 },
            "step {s}: memo-on conversion delta"
        );
        assert_eq!(
            delta_off, 4,
            "step {s}: memo-off conversion delta (two positions consumers, cells, attention)"
        );
        count_on = c_on;
        count_off = c_off;
    }

    assert_eq!(count_on, 9, "memo-on total over four steps (3 + 2 + 2 + 2)");
    assert_eq!(count_off, 16, "memo-off total over four steps (4 per step)");
    assert!(
        count_on < count_off,
        "the memo must reduce conversions: on={count_on} vs off={count_off}"
    );
    assert_eq!(on.cuda_mut().unwrap().captured_count(), 0);
    assert_eq!(off.cuda_mut().unwrap().captured_count(), 0);
}
