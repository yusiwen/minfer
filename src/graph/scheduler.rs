//! Backend scheduler (Phase 3→4: assign → split → execute).
//!
//! Mirrors llama.cpp's `ggml_backend_sched_split_graph` + `compute_splits`:
//! - `assign_backends`: per-op capability-driven assignment
//! - `split_graph`: partition into contiguous same-backend splits, deriving
//!   cross-split inputs/outputs
//! - `execute`: per split — retire the previous backend (`retire`, which since
//!   #138 does not block the host when the backend can order its close on its own
//!   stream), copy split inputs across backends, run the nodes (each backend
//!   batches its ops into one command buffer, flushed at the boundary via
//!   `synchronize`), then a final sync. Each staged input's wait is **deferred to
//!   its first use**, and whatever is left over is drained at the end.
//!
//! Nodes execute in **build order** (the builder appends sources before
//! consumers, so this is a valid topological order — matching ggml, which
//! executes `nodes[0..n_nodes]` in order). This guarantees e.g. that a KV
//! store node executes before the attention that reads the KV view.

use super::alloc::GraphAllocator;
use super::backend::{Backend, KvProvider};
use super::ops::{NodeMeta, Op};
use super::{Backend as BackendTag, BufRef, CNode, ComputeGraph, NodeId};

/// A contiguous subgraph executed on one backend.
#[derive(Debug, Clone)]
pub struct Split {
    pub backend: BackendTag,
    /// Node id range [start, end) in graph.nodes.
    pub node_range: (usize, usize),
    /// Nodes whose source values live on another backend (copied in).
    pub inputs: Vec<NodeId>,
    /// Nodes consumed by a later split on another backend (copied out).
    pub outputs: Vec<NodeId>,
}

impl Split {
    fn new(backend: BackendTag, start: usize) -> Self {
        Self {
            backend,
            node_range: (start, start),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }
}

pub struct BackendScheduler {
    /// Where this scheduler's per-op timings go, if anywhere. A value it holds
    /// rather than a process-wide flag another thread can flip under it (#173).
    timing: crate::optiming::TimingMode,
}

impl Default for BackendScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendScheduler {
    /// The production scheduler: follow `MINFER_OP_TIMING` and record into the
    /// process-global sink when it is on.
    pub fn new() -> Self {
        Self {
            timing: crate::optiming::TimingMode::Global,
        }
    }

    /// Assign every node to the best backend that supports it (capability
    /// driven via the allocator's backend registry).
    ///
    /// E5: the node's block is part of the question — `supports_for` keeps a node whose
    /// block the offload plan left on the CPU off the device, so a partially offloaded
    /// model never runs a block whose weights were never registered there.
    pub fn assign_backends(&self, graph: &mut ComputeGraph, alloc: &GraphAllocator) {
        for node in &mut graph.nodes {
            if node.backend.is_some() {
                continue; // keep explicit assignments
            }
            node.backend = alloc
                .supports_for(&node.op, node.out_dtype, node.layer)
                .or(Some(BackendTag::CPU));
        }
    }

    /// Partition the graph into contiguous same-backend splits.
    /// Cross-split inputs/outputs are derived from the src edges.
    pub fn split_graph(&self, graph: &ComputeGraph) -> Vec<Split> {
        let n = graph.n_nodes();
        let mut splits: Vec<Split> = Vec::new();
        let mut cur: Option<BackendTag> = None;
        let mut split = Split::new(BackendTag::CPU, 0);
        for id in 0..n {
            let node = graph.node(id);
            let b = node
                .backend
                .unwrap_or_else(|| cur.unwrap_or(BackendTag::CPU));
            if let Some(c) = cur {
                if b != c {
                    split.node_range.1 = id;
                    splits.push(std::mem::replace(&mut split, Split::new(b, id)));
                }
            } else {
                split = Split::new(b, id);
            }
            cur = Some(b);
        }
        split.node_range.1 = n;
        splits.push(split);

        // cross-split edges: a node's src on a different split's backend
        let mut split_of = vec![0usize; n];
        for (si, s) in splits.iter().enumerate() {
            for id in s.node_range.0..s.node_range.1 {
                split_of[id] = si;
            }
        }
        for si in 0..splits.len() {
            for id in splits[si].node_range.0..splits[si].node_range.1 {
                let node = graph.node(id);
                for &src in &node.src {
                    let src_split = split_of[src];
                    if src_split != si {
                        if !splits[si].inputs.contains(&src) {
                            splits[si].inputs.push(src);
                        }
                        if !splits[src_split].outputs.contains(&src) {
                            splits[src_split].outputs.push(src);
                        }
                    }
                }
            }
        }
        splits
    }

    /// Execute the graph split by split (llama.cpp `compute_splits` shape).
    pub fn execute(&self, graph: &ComputeGraph, alloc: &mut GraphAllocator) -> Result<(), String> {
        // C1 gate (Phase C). While the KV mapping is the identity, a backend may
        // index the arenas with the raw `positions` input — which is what all
        // three implement. Once C2 introduces a hole or a window the mapping
        // stops being the identity, the resolved cell array must reach the
        // kernel instead, and a backend that has not been ported has to refuse
        // the node rather than write the wrong row (standing rule 2: never a
        // silent wrong answer). It never fires today; it exists so C2 cannot
        // ship the hazard by accident, and the day it fires is the day a backend
        // is missing its port.
        if !alloc.kv_is_identity() {
            return Err(
                "KV cell mapping is no longer the identity: the resolved cell array must be \
                 passed to the backend, and no backend consumes it yet (Phase C / C2)"
                    .to_string(),
            );
        }
        #[cfg(debug_assertions)]
        debug_assert!(graph.topo_order().is_ok(), "graph is not a valid DAG");
        let splits = self.split_graph(graph);
        // Issue #188: a CUDA split no longer takes the #185 device-entry guard.
        // Each `CudaBackend` owns a non-blocking stream and a capture window on
        // that stream, and the capture mode is thread-local, so two device graph
        // executions no longer share — or invalidate — each other's capture.
        // #188 narrowed the guard to the unbound legacy `layer_gpu` path; #241
        // then deleted that path, and the guard module with it, so there is no
        // device-entry exclusion left anywhere in the engine.
        if crate::config::get().graph_trace {
            for (si, s) in splits.iter().enumerate() {
                eprintln!(
                    "[graph] split {si}: {:?} nodes {}-{}",
                    s.backend, s.node_range.0, s.node_range.1
                );
            }
            let mut by = std::collections::BTreeMap::new();
            for n in &graph.nodes {
                *by.entry((
                    format!("{:?}", n.op).split('{').next().unwrap().to_string(),
                    n.backend.map(|b| format!("{b:?}")).unwrap_or_default(),
                ))
                .or_insert(0usize) += 1;
            }
            for (k, v) in by {
                eprintln!("[graph] op {:<12} backend {:<7} x{v}", k.0, k.1);
            }
        }
        let mut prev_backend: Option<BackendTag> = None;
        // P2 trace (MINFER_TRACE) + P3 live (viz): read back every node's
        // output (stats + downsampled sample). Checked once per execute() call;
        // one step per execute() (prefill = 1 step, each decode forward = 1).
        // Capture happens AFTER each node executes (this step's data):
        //   CPU → read immediately; Metal → blit into staging at split end,
        //   read after the split's command buffer is submitted (one submit per
        //   split — no per-node GPU flush). KV regions are skipped on Metal
        //   (staging would be huge; captured in full on CPU). Inputs are
        //   host-filled by the allocator → read directly.
        let trace_on = crate::trace::enabled();
        #[cfg(feature = "observe")]
        let live_on = crate::live::enabled();
        #[cfg(not(feature = "observe"))]
        let live_on = false;
        let capture = trace_on || live_on;
        // F8: the timing destination is resolved once per execute() — the
        // process flag (Global) is a cached relaxed load — so the per-node check
        // is a branch and the clock is only read when the sink is `Some`. #173:
        // the sink is per-scheduler, so a caller-owned sink reads only its own
        // rows.
        let timing = self.timing.resolve();
        if trace_on {
            crate::trace::begin_step();
        }
        #[cfg(feature = "observe")]
        if live_on {
            crate::live::begin_step();
        }
        // (node_id, src_buf_id) for the current Metal split, then (node_id,
        // staging_id) awaiting readback after that split's sync.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let mut metal_srcs: Vec<(usize, usize)> = Vec::new();
        let mut staged: Vec<(usize, usize)> = Vec::new();
        // CUDA capture: node ids whose outputs were queued into the pinned
        // capture staging this split, drained (one sync) at the boundary.
        // Always empty without the `cuda` feature (the push sites below are
        // gated the same way) — declared unconditionally so the boundary
        // `flush_cuda_captures` calls compile on every configuration.
        let mut cuda_caps: Vec<usize> = Vec::new();
        for split in &splits {
            if let Some(pb) = prev_backend {
                if pb != split.backend {
                    // F5 (#137, Metal): a Metal source's staging blit is encoded
                    // into the **producer split's still-open command buffer**, so it
                    // is ordered behind that split's kernels in the same submission —
                    // the repo's "one Metal command buffer per split" rule and a
                    // correctness requirement: a standalone boundary command buffer
                    // commits before the producer's buffer and reads its source window
                    // before the producer's kernels write it — a missing-dependency race,
                    // not a kernel perturbation (F5 S4 in `docs/ARCHITECTURE-EXECUTION-PLAN.md`).
                    // Those copies therefore run *before* `retire` submits that
                    // buffer, but only when the async substrate is active: the
                    // `MINFER_SYNC_COPIES=1` reference must read the source after
                    // the producer finished, exactly as it always did. Every other
                    // copy keeps the post-retire order (CUDA's D2H must not land
                    // inside an open capture window; a device destination declines
                    // phase A anyway). The post-retire loop below re-requests every
                    // input; the pre-run ones are a pending no-op there.
                    let pre_retire = pb == BackendTag::METAL
                        && split.backend == BackendTag::CPU
                        && crate::graph::copystats::async_copies_enabled();
                    if pre_retire {
                        for &inp in &split.inputs {
                            if alloc
                                .node_buffer(inp)
                                .map_or(false, |b| b.backend == BackendTag::METAL)
                            {
                                alloc.copy_across(graph.uid, inp, split.backend)?;
                            }
                        }
                    }
                    // 1. #138 ([#138]): retire the previous backend's async work
                    //    **without blocking the host** where the backend can order
                    //    it on its own stream. The close itself is not skipped — a
                    //    CUDA capture window is instantiated and launched, and the
                    //    MMQ memoization is dropped, exactly as `synchronize` did —
                    //    but the `cudaStreamSynchronize` is gone: the copies
                    //    enqueued in step 2 run on that same stream and are
                    //    therefore already ordered behind this split's work, so a
                    //    host block here buys no ordering. A backend whose boundary
                    //    work *is* a submission (Metal) still blocks here, which is
                    //    what `Backend::retire`'s default body expresses.
                    alloc.retire_backend(pb);
                    // 1b. staged Metal/CUDA captures are valid now — read back
                    flush_metal_captures(graph, alloc, &mut staged, trace_on, live_on);
                    flush_cuda_captures(graph, alloc, &mut cuda_caps, trace_on, live_on);
                    // 2. F5 phase A — enqueue this split's cross-backend staging
                    //    copies. A device source's transfer is an async
                    //    `cudaMemcpyAsync` plus a recorded event; nothing here
                    //    blocks the host on a copy, and the boundary enqueues every
                    //    input before any of them is waited on, so the copies overlap
                    //    each other and the consumer's independent work. An input
                    //    already staged before the retire (the Metal case above) is
                    //    a pending no-op here.
                    for &inp in &split.inputs {
                        alloc.copy_across(graph.uid, inp, split.backend)?;
                    }
                    // 3. #138 phase B is **deferred**: the boundary no longer waits
                    //    per input here. Each staged entry's single wait is issued at
                    //    the consumer's first read (`cross_input_ready` in the node
                    //    loop below), and anything nothing reads is drained after the
                    //    last split. The missing-wait gate is unchanged: a consumer
                    //    that reaches `cross_input` with the entry still pending is a
                    //    loud `Err`. See `docs/BACKEND-REGISTRY-DESIGN.md` §11.
                }
            }
            // CUDA Graph replay (Phase 7d): a captured split replays its whole
            // node loop as one launch. Disabled under MINFER_TRACE/viz
            // capture (per-node host readbacks inside a capture window are
            // illegal — they would corrupt the recorded graph).
            #[cfg(feature = "cuda")]
            let replayed = if capture || split.backend != BackendTag::CUDA {
                false
            } else {
                let c = alloc.cuda_mut().ok_or("CUDA backend not enabled")?;
                c.graph_replay(graph.uid, split.node_range, graph.capture_nt_hint())
            };
            #[cfg(not(feature = "cuda"))]
            let replayed = false;
            if replayed {
                // the captured launch covers every node of this split (the
                // boundary sync of the NEXT split still closes it out)
                prev_backend = Some(split.backend);
                continue;
            }
            for id in split.node_range.0..split.node_range.1 {
                let node = graph.node(id);
                if capture && node.is_input() {
                    // inputs are host-filled before execute — no pending GPU
                    // work, so reading them here is always current
                    if let Some(br) = alloc.node_buffer(id) {
                        if let Some(d) = read_host_buffer(alloc, br.backend, br.id)
                            .and_then(|d| window_of(br, d))
                        {
                            record_node_data(node, d, trace_on, live_on);
                        }
                    }
                }
                if node.is_input() {
                    continue; // data pre-filled by the allocator
                }
                // dead nodes (no consumers, not outputs) get no buffer — the
                // fusion pass can orphan them (e.g. silu folded into SwiGLU);
                // they are skipped, not executed
                let Some(br) = alloc.node_buffer(id) else {
                    continue;
                };
                if br.backend != split.backend {
                    let op_full = format!("{:?}", node.op);
                    let op = op_full.split(['(', '{']).next().unwrap_or("?");
                    return Err(format!(
                        "node {id} ({op}) buffer on {:?} but executing split is {:?} (assignment/alloc mismatch)",
                        br.backend, split.backend
                    ));
                }
                let mut in_bufs = Vec::with_capacity(node.src.len());
                for &s in &node.src {
                    // A split-boundary staging copy takes precedence, but only
                    // the one made FOR this split's backend: the staging map is
                    // keyed by (node, destination backend), so a node consumed
                    // by two different backends has one buffer each and neither
                    // consumer can pick up the other's. Otherwise fall back to
                    // the node's canonical buffer (already on this split's
                    // backend when no copy was needed).
                    //
                    // F5/#138: `cross_input_ready` (not the raw `cross_buffer`) —
                    // it issues a still-pending entry's phase-B wait *here*, at
                    // this consumer's first use, and then hands the buffer over
                    // through the checked `cross_input`, whose refusal of a
                    // pending entry is the missing-wait gate. Deferring the wait
                    // to this point is what lets the boundary's other copies stay
                    // in flight while this node runs.
                    let sbr = alloc
                        .cross_input_ready(graph.uid, s, split.backend)?
                        .or_else(|| alloc.node_buffer(s))
                        .ok_or_else(|| format!("node {s} has no allocated buffer"))?;
                    in_bufs.push(sbr);
                }
                // resolve the layer's KV region pair BEFORE the mutable backend
                // borrow (the backend needs it for KV store / attention)
                let kv_pair = match &node.op {
                    Op::KvcacheStore { layer } => alloc.kv_pair(*layer),
                    Op::FusedQKV { layer } => alloc.kv_pair(*layer),
                    Op::QkvBiasRopeStore { layer } => alloc.kv_pair(*layer),
                    Op::FusedQkvNorm { layer } => alloc.kv_pair(*layer),
                    Op::Attn { .. } => match &node.meta {
                        NodeMeta::Attn(m) => alloc.kv_pair(m.layer),
                        _ => None,
                    },
                    _ => None,
                };
                // NOTE: execution follows node id order (build order), which is
                // the graph's topological order by construction.
                //
                // F8: per-op timing wraps exactly this dispatch. `t0` is `None`
                // when this scheduler has no timing sink (the default path with
                // `MINFER_OP_TIMING` unset), so timing off means the clock is
                // never read. See `crate::optiming` for what the interval does
                // and does not attribute.
                let t0 = timing.map(|_| std::time::Instant::now());
                // F4: one dispatch for every backend — the registry entry's pool
                // hook, then the trait's `execute_node` on it. The per-backend
                // `#[cfg]` arms (and their "unavailable" strings) are gone; a
                // backend whose pool is not enabled is a loud error naming it.
                let pool = alloc.pool_mut(split.backend).ok_or_else(|| {
                    format!(
                        "{} backend not enabled: {}",
                        split.backend.name(),
                        crate::graph::registry::unavailable_reason(split.backend)
                            .unwrap_or("the backend's pool is not enabled")
                    )
                })?;
                // #171: the one backend execute entry is both a
                // failure-injection chokepoint (`MINFER_TEST_CALL_FAIL=execute_node`)
                // and an observable site (`testfail::checked("execute_node")`), so a
                // gate can prove a node really ran instead of trusting the dispatch.
                crate::testfail::note_checked("execute_node");
                crate::testfail::guard("execute_node")?;
                pool.execute_node(node, &in_bufs, br, kv_pair)?;
                if let (Some(t0), Some(sink)) = (t0, timing) {
                    sink.record(crate::optiming::op_index(&node.op), t0.elapsed());
                }
                // CAPTURE AFTER EXECUTION — this step's output
                if capture {
                    // KV regions are huge (n_embd × n_ctx per layer) — skipped
                    // on both backends (page shows "no data for this node in this
                    // step"); everything else is captured.
                    let is_kv = matches!(node.op, Op::KvcacheStore { .. } | Op::KvcacheLoad { .. });
                    if !is_kv {
                        match br.backend {
                            BackendTag::CPU => {
                                if let Some(d) =
                                    alloc.cpu().read_host(br.id).and_then(|d| window_of(br, d))
                                {
                                    record_node_data(node, d, trace_on, live_on);
                                }
                            }
                            #[cfg(all(target_os = "macos", feature = "metal"))]
                            BackendTag::METAL => {
                                metal_srcs.push((id, br.id));
                            }
                            // CUDA: queue an async D2H into the pinned capture
                            // staging (stream-ordered — pool buffers recycle
                            // intra-split, so the copy must sit behind the
                            // producing kernel); ONE sync at the split
                            // boundary drains it all. Buffers that do not fit
                            // under the staging ceiling fall back to the
                            // per-node sync copy (GB-scale prefill tensors).
                            #[cfg(feature = "cuda")]
                            BackendTag::CUDA => {
                                if let Some(c) = alloc.cuda_mut() {
                                    if c.capture_enq(br.id) {
                                        cuda_caps.push(id);
                                    } else if let Some(v) = c.copy_to_host(br.id) {
                                        if let Some(d) = window_of(br, &v) {
                                            record_node_data(node, d, trace_on, live_on);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            // encode this split's Metal captures as one blit pass (after all of
            // its kernels, so the staging holds this step's output)
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if !metal_srcs.is_empty() {
                let src_ids: Vec<usize> = metal_srcs.iter().map(|&(_, b)| b).collect();
                let dsts = alloc
                    .metal_mut()
                    .ok_or("Metal backend not enabled")?
                    .capture_split(&src_ids)?;
                for ((nid, _), st) in metal_srcs.iter().zip(dsts.into_iter()) {
                    staged.push((*nid, st));
                }
                metal_srcs.clear();
            }
            prev_backend = Some(split.backend);
        }
        // #138: every staged entry owes exactly one wait. The consumer path
        // issued the ones it read; this drains the rest (a split the replay path
        // skipped, a node without a buffer), so `copies == waits` holds no matter
        // what the consumer did with its inputs — and so a pinned slab and its
        // event cannot outlive the execution that opened them.
        alloc.drain_cross_pending()?;
        if let Some(pb) = prev_backend {
            alloc.sync_backend(pb);
            flush_metal_captures(graph, alloc, &mut staged, trace_on, live_on);
            flush_cuda_captures(graph, alloc, &mut cuda_caps, trace_on, live_on);
        }
        Ok(())
    }
}

/// Slice a physical host read of a pool buffer down to the window its node owns.
///
/// E4 S2 rounds a pooled activation buffer up to its size class, so the read is
/// routinely longer than the node's data: capture must report the node's
/// elements, never the padding (which holds another buffer's stale bytes and
/// would silently change the viz's counts and statistics). `None` when the read
/// is shorter than the reference, which would be an allocation bug.
fn window_of(br: BufRef, data: &[f32]) -> Option<&[f32]> {
    data.get(br.offset..br.offset + br.len)
}

/// Read a buffer's host data. CPU: direct. Metal: only safe for host-filled
/// inputs (no pending GPU work); staged Metal outputs go through
/// `flush_metal_captures` instead.
///
/// F4: the trait's borrowed `read_host` through the registry's pool hook — not
/// the `host_read` hook, because a device whose read is a *copy* (CUDA) has no
/// borrowed form (`read_host` is `None` there), which is exactly the pre-F4
/// answer for this path.
fn read_host_buffer(alloc: &GraphAllocator, backend: BackendTag, id: usize) -> Option<&[f32]> {
    alloc.pool(backend)?.read_host(id)
}

/// Analyze + record one node's output (shared by the immediate and the staged
/// Metal paths).
fn record_node_data(node: &CNode, data: &[f32], trace_on: bool, live_on: bool) {
    let dn = crate::graph::json::dtype_name(node.out_dtype);
    let (stats, values, stride, n_total) = crate::trace::analyze(dn, data);
    if trace_on {
        crate::trace::record_node(node.id, dn, stats, values.clone(), stride, n_total);
    }
    #[cfg(feature = "observe")]
    if live_on {
        crate::live::record_node(
            node.id,
            &node.name,
            crate::graph::json::op_name(&node.op),
            dn,
            stats,
            &values,
            stride,
            n_total,
        );
    }
    #[cfg(not(feature = "observe"))]
    let _ = live_on;
}

/// Read back staged Metal captures (valid after their split's command buffer
/// was submitted by `sync_backend`), then return the staging buffers to the
/// free list.
fn flush_metal_captures(
    graph: &ComputeGraph,
    alloc: &mut GraphAllocator,
    staged: &mut Vec<(usize, usize)>,
    trace_on: bool,
    live_on: bool,
) {
    // `staged` is only ever populated by Metal splits (above), so on non-macOS
    // it is always empty; the whole read-back body lives on macOS only.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        for (id, st) in staged.drain(..) {
            let node = graph.node(id);
            let br = alloc.node_buffer(id);
            if let (Some(d), Some(br)) = (alloc.metal().and_then(|m| m.read_staging(st)), br) {
                if let Some(d) = window_of(br, d) {
                    record_node_data(node, d, trace_on, live_on);
                }
            }
        }
        if let Some(m) = alloc.metal_mut() {
            m.release_staging_all();
        }
    }
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    let _ = (graph, alloc, staged, trace_on, live_on);
}

/// Read back the CUDA capture staging (one stream sync inside `capture_drain`,
/// valid after the split's `sync_backend` boundary) and emit the queued node
/// events in enqueue order.
#[cfg(feature = "cuda")]
fn flush_cuda_captures(
    graph: &ComputeGraph,
    alloc: &mut GraphAllocator,
    caps: &mut Vec<usize>,
    trace_on: bool,
    live_on: bool,
) {
    if caps.is_empty() {
        return;
    }
    let Some(c) = alloc.cuda_mut() else {
        caps.clear();
        return;
    };
    let data = c.capture_drain();
    for (nid, v) in caps.drain(..).zip(data) {
        let node = graph.node(nid);
        let Some(br) = alloc.node_buffer(nid) else {
            continue;
        };
        if let Some(d) = window_of(br, &v) {
            record_node_data(node, d, trace_on, live_on);
        }
    }
}

/// Non-CUDA stub: `caps` is only ever populated by CUDA splits, so without
/// the `cuda` feature it is always empty here (same pattern as the
/// non-macOS stub of `flush_metal_captures`).
#[cfg(not(feature = "cuda"))]
fn flush_cuda_captures(
    graph: &ComputeGraph,
    alloc: &mut GraphAllocator,
    caps: &mut Vec<usize>,
    trace_on: bool,
    live_on: bool,
) {
    let _ = (graph, alloc, caps, trace_on, live_on);
}

#[cfg(test)]
mod tests;
