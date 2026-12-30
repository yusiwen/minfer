//! CUDA graph backend (Phase 7).
//!
//! Wraps the [`crate::cuda::CudaState`] singleton in the graph [`Backend`]
//! trait contract (`src/graph/backend.rs`), mirroring `metal_backend.rs` where
//! the mechanics allow: a device buffer pool with a byte-length free list,
//! name → device-pointer weight resolution, sync H2D/D2H host transfers, and
//! per-op kernel dispatch on the shared stream. Design + rollout:
//! `docs/CUDA-BACKEND-DESIGN.md`.

use super::alloc::GraphAllocator;
use super::backend::Backend;
use super::ops::{FusedOp, FusedQkvNormWeights, NodeMeta, Op};
use super::{Backend as BackendTag, BufRef, CNode, DType, NodeId};
use crate::vec_ops::RopeStyle;

struct CudaBuf {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
}

/// #862: the plane is sized in row buckets so a run of slightly-different prompts
/// does not grow (and re-capture) the scratch on every forward. One bucket at hd
/// 128 is 512 KiB per plane.
pub(crate) const PLANE_ROW_BUCKET: usize = 256;

/// #862: how many rows the packed causal staging plane needs.
///
/// `region_rows` is the KV region's capacity (the arena — today's behaviour when
/// there is no hint); `hint` is the host's `max(position) + 1` for the forward
/// about to run. The answer is the hint rounded up to [`PLANE_ROW_BUCKET`],
/// capped by the arena, and the arena when no hint exists. Pure so the sizing has
/// pass/fail cases without a device.
pub(crate) fn plane_rows(region_rows: usize, hint: usize) -> usize {
    if hint == 0 || region_rows == 0 {
        return region_rows;
    }
    let bucketed = hint
        .div_ceil(PLANE_ROW_BUCKET)
        .saturating_mul(PLANE_ROW_BUCKET);
    bucketed.min(region_rows)
}

pub struct CudaBackend {
    state: &'static crate::cuda::CudaState,
    /// Issue #188: **this backend's own device stream**. Every launch, copy,
    /// event, capture/replay and synchronize this backend issues is bound to
    /// this stream for the duration of the operation
    /// (`crate::cuda::bind_stream`), so two engines in one process run — and
    /// capture — concurrently instead of sharing `CudaState`'s process-wide
    /// stream and its one capture window. Created `cudaStreamNonBlocking` so it
    /// does not join the legacy default stream's implicit global
    /// synchronization, which is what let one engine's host-side `cudaMemcpy`
    /// invalidate another engine's capture.
    ///
    /// It is freed in [`Drop`], after the pool, the scratches and the captured
    /// graphs are released (a `cudaFree` on a stream that still has queued work
    /// is ordered by the driver, but destroying the stream last keeps the
    /// teardown order obvious).
    stream: *mut std::ffi::c_void,
    /// 8b / C4 S2b / #153: the KV cache **layout** as a `crate::cuda::KV_LAYOUT_*` code
    /// (f32 / f16 / q8_0). It is **per engine**: the loaded model's resolved
    /// `KvFormat` reaches this backend through `GraphAllocator::set_kv_format` (the
    /// same stamp the CPU kernels get), so two engines with different formats hold
    /// different tags in one process. The tag is what selects the store, the
    /// attention kernel, the `copy_cells` stride **and** the captured-graph
    /// identity, so a packed region can never be addressed as f32 rows and a graph
    /// captured for one layout never replays for another.
    kv_layout: i32,
    pool: Vec<CudaBuf>,
    free: Vec<usize>,
    /// Bumped on every pool allocation (fresh or free-list reuse). A captured
    /// CUDA Graph (7d) is only valid while the node → device-pointer mapping
    /// is unchanged, and any alloc_buffer() call may change it.
    pool_gen: u64,
    /// Device scratch holding raw-int32 positions decoded from the f32-bits
    /// I32 input buffers (grown on demand; freed in Drop alongside the pool).
    /// i32 staging, **one buffer per converted source input** (fix, 2026-09-19).
    ///
    /// A single shared scratch was wrong. Inside one execution window a graph
    /// converts `positions` for the KV store and `attn_span` for attention; the
    /// second conversion overwrote the first *before its launch had run*, so the
    /// store wrote rows derived from the span's `lo` values instead of the
    /// positions. That is invisible when they coincide — which is exactly why the
    /// degenerate E1b fixture (`positions` `[0, 2]` == the span's `lo` block) and
    /// every causal graph passed, while a windowed graph with a real prompt
    /// produced garbage (plan §14). Keyed by source buffer id; `pos_memo`
    /// tracks which inputs were already converted in the current window.
    pos_scratch: std::collections::HashMap<usize, (*mut std::ffi::c_void, usize)>,
    /// #1142: per-input conversion memo for [`Self::positions_i32`] — input
    /// buffer id → `(exec_gen, pool_gen)` of the last `bits_to_i32` into that
    /// input's scratch. A hit skips the launch and reuses the scratch pointer:
    /// every consumer of one input inside the same execution window needs the
    /// same int32 values. `exec_gen` advances in `synchronize()` and `retire()`
    /// (the boundaries that also clear the MMQ cache), `pool_gen` invalidates
    /// on any pool/scratch/staging reallocation, and `write_host_window` drops
    /// the entry of the input it overwrites. A capture window clears it too,
    /// so the conversion kernel is always recorded in the graph.
    pos_memo: std::collections::HashMap<usize, (u64, u64)>,
    /// #1142: one execution-window generation for `pos_memo`, bumped at every
    /// window boundary and when a capture window opens.
    exec_gen: u64,
    /// Test-only (#1142): when false, `positions_i32` ignores memo hits so a
    /// differential gate can compare memo-on and memo-off bitwise; the scratch
    /// stays per input and every request re-launches the conversion.
    #[cfg(test)]
    pos_memo_enabled: bool,
    /// Test-only (#1142): number of `f32_bits_to_i32` launches issued by
    /// `positions_i32`, asserted by the memo gates.
    #[cfg(test)]
    pos_conversions: u64,
    /// #862/#1200: the most recent `positions` bound the host announced
    /// (`max(position) + 1`, recorded by `note_plane_rows` from every
    /// `GraphAllocator::fill_input_i32` positions fill; the window itself is
    /// device data by the time attention runs). Two consumers read it: the
    /// causal prefill's packed staging plane (#862, sized from
    /// [`plane_rows`]`(region_rows, hint)` instead of the whole arena) and the
    /// `graph_replay_step` regime check (#1200, which needs the current
    /// forward's bound *before* any node runs).
    ///
    /// It is a scalar because a `positions` input is `I32`: the allocator
    /// assigns it to the CPU backend and the CUDA Attn node reads a
    /// **cross-backend staging buffer** whose id is not the input's node id, so
    /// a per-buffer lookup never matched a rebuilt model graph (#1202). 0 = no
    /// positions fill yet.
    positions_rows: usize,
    /// #1200: the nkv regime constraint accumulated during an open capture
    /// window over the graph's `nt == 1` split-attention nodes: bit 0 = an
    /// incumbent-only launch was recorded, bit 1 = a hybrid-only launch was
    /// recorded (see [`CapturedGraph::attn_regime`]). Reset when a window opens.
    capture_attn_regime: u8,
    /// #862: the largest staging plane this backend has asked for, in bytes. A
    /// growth makes `CudaState`'s scratch free the old pointer and allocate a new
    /// one, so it bumps `pool_gen` exactly like `pos_scratch`'s growth does — a
    /// captured prefill that embedded the old plane address must re-capture rather
    /// than replay into freed memory.
    kv_stage_bytes: usize,
    /// Captured CUDA Graphs (Phase 7d), keyed by (graph uid, split node
    /// range) and valid only for the pool_gen captured at. Few entries: one
    /// per executed split of each reused graph (decode captures; a one-shot
    /// prefill never passes warmup).
    graph_execs: Vec<CapturedGraph>,
    /// Direct-launch warmup counter per (uid, range): the 3rd consecutive
    /// execution enters capture (llama.cpp warms up twice).
    graph_runs: std::collections::HashMap<(u64, (usize, usize)), u32>,
    /// #878 step 4: nodes whose fused A producer is safe (every consumer reads
    /// the transposed plane); computed per graph by `set_fused_a_map`. #1087
    /// also admits the strict mixed legacy+Q8_0 window (mode 1 only): the
    /// transposed plane serves the legacy consumers, while the Q8_0 consumers
    /// read the f32 output the producer still writes.
    fused_a_transposed: std::collections::HashSet<usize>,
    /// #1013/#1072: the strict skip-write subset of `fused_a_transposed`. Every
    /// direct consumer must be a CUDA Q4_K/Q5_K/Q6_K MatMul (non-transposed B,
    /// input dim multiple of 256, registered weight; Q5_K also needs its raw-NB
    /// gate on), the consumer group must be the immediately following nodes,
    /// and the producer must not be a graph output. Computed per graph by
    /// `set_fused_a_map` after weights are registered; the dispatch's per-node
    /// mode uses it for mode 2.
    fused_a_kquant_skip: std::collections::HashSet<usize>,
    /// #1002: nodes whose fused A producer may write the q8_0 panel's
    /// pre-swizzled plane (every consumer is a q8_0 MatMul); computed per
    /// graph by `set_fused_a_map`.
    fused_a_q80: std::collections::HashSet<usize>,
    /// #1081/#1084: attention nodes whose output may be written as the K-quant/
    /// legacy pad40_t plane in mode 1. The whole-256 strict window requires
    /// every direct consumer to be a CUDA non-transposed Q4_K/Q5_K/Q6_K or
    /// legacy raw-NB MatMul with `in_dim == n_head*hd` in the immediately
    /// following contiguous window, and the producer not a graph output.
    /// #1084 adds legacy-only tail windows (`in_dim % 32 == 0`,
    /// `in_dim % 256 != 0`) to this mode-1 set; they are never skip-eligible.
    fused_a_pad40: std::collections::HashSet<usize>,
    /// #1084: the strict whole-256 skip-write subset of `fused_a_pad40`. Tail
    /// attention nodes (`(n_head*hd) % 256 != 0`) are deliberately absent, so
    /// they always run mode 1 (f32 output written) even under a global mode-2
    /// request. Computed per graph by `set_fused_a_map`.
    fused_a_pad40_skip: std::collections::HashSet<usize>,
    /// #1185: decode (nt == 1) attention nodes whose output may fuse the pad40
    /// plane into `gqa_attn_split_combine`. Every direct, immediately
    /// following consumer must be a CUDA non-transposed decode-MMVQ MatMul
    /// with `in_dim == n_head*hd` that reads the pad40 activation plane, `hd`
    /// must be a whole number of warps, and the producer must not be a graph
    /// output. Computed per graph by `set_fused_a_map`.
    decode_attn_pad40: std::collections::HashSet<usize>,
    /// #1006: the strict skip-write subset of `fused_a_q80`. Every direct
    /// consumer must be a CUDA q8_0 MatMul with a registered q8 pad48 plane,
    /// and the consumer group must be the immediately following nodes so the
    /// MmqCache `dead_write` window holds. Computed per graph by
    /// `set_fused_a_map` after weights are registered.
    fused_a_q80_panel: std::collections::HashSet<usize>,
    /// Open capture window (armed by `graph_replay`, closed by `synchronize`).
    capturing: Option<(u64, (usize, usize))>,
    /// `MINFER_NO_CUDA_GRAPH=1` (at construction) or a capture failure
    /// (session-wide) force the plain direct-launch path.
    graphs_mode: GraphMode,
    /// 8g②: prefill capture gate. R3-B (2026-08-31): DEFAULT ON — repeated
    /// identical-nt prefills (server/slot scenario) capture after the usual
    /// 3-run protocol; a one-shot CLI prefill never reaches 3 runs and pays
    /// nothing. `MINFER_NO_PREFILL_CAPTURE=1` restores the old default-off
    /// (`MINFER_CAPTURE_PREFILL=1` is now redundant but still accepted).
    prefill_capture: bool,
    /// #218: how many direct-launch warmup runs of a `(uid, range)` key happen
    /// before capture opens (default 3, llama.cpp's protocol). This is
    /// **load-bearing beyond the capture heuristic**: the prefill-GEMM >48 KiB
    /// dynamic-smem attribute is set lazily on an instantiation's first launch
    /// and cached, so the warmup is what guarantees that
    /// `cudaFuncSetAttribute` runs **outside** every capture window
    /// (`docs/CUDA-BACKEND-DESIGN.md` §2.4). Do not lower it without reading
    /// that section.
    ///
    /// Test-only seam: `MINFER_TEST_CAPTURE_WARMUP=<n>` lowers it so a gate can
    /// drive the opt-in into the window on purpose (the #218 mutation arm). A
    /// non-test build always uses 3.
    capture_warmup: u32,
    /// Viz/trace capture staging: async D2H of captured node outputs queued
    /// right after each node's launch (stream-ordered — pool buffers recycle
    /// intra-split), drained with one sync at the split boundary. Replaces
    /// the per-node `copy_to_host` full-stream sync in the scheduler.
    cap: crate::cuda::CaptureStaging,
    /// F5 (#58): pinned host slabs used as the intermediate of an **asynchronous**
    /// cross-backend D2H staging copy. D2H has no device-side destination, so the
    /// transfer always lands in host memory, and a pageable destination would make
    /// the driver bounce through its own pinned buffer and block — exactly what F5
    /// removes. Slabs are grown on demand and reused through `in_use`, so a
    /// steady-state boundary allocates nothing.
    cross_slabs: Vec<CrossSlab>,
    /// F5: the cross-backend staging copies this backend has **enqueued but not
    /// yet waited on**. The allocator's phase B (`await_cross`) drains them; a
    /// record left here past the boundary is the missing-wait bug, and the
    /// allocator's pending map turns the consumer's next read into a loud error.
    cross_pending: Vec<CrossPending>,
    /// F5: how many **blocking** device→host readbacks (`copy_to_host`) this
    /// backend performed. Device tests read it to prove the async boundary path
    /// issues none; it is the device-level twin of
    /// `copystats::CrossCopyStats::blocking_host_copies`. An atomic because the
    /// read path takes `&self` (the trait's `read_host` shape).
    blocking_readbacks: std::sync::atomic::AtomicU64,
    /// Issue #185: how many times **this backend** blocked the host on a whole
    /// stream (`CudaState::sync`). Per instance, never process-wide: the F5
    /// gates compare the async arm's stalls against the synchronous arm's, and
    /// under a parallel harness a *foreign* test's syncs landed between the two
    /// snapshots (run A: the async arm read 4160 stalls against the synchronous
    /// arm's 728 — the harness's own load, not the async path). Same hazard and
    /// same fix as `blocking_readbacks`, which was per-instance from the start.
    stream_syncs: std::sync::atomic::AtomicU64,
    /// #138: the high-water mark of [`Self::cross_slabs`] entries in use at once
    /// — i.e. how many cross-backend copies were **enqueued but not yet waited
    /// on** simultaneously. This is the device-side measurement of the ticket's
    /// overlap claim: a boundary that waits per input (F5) cannot exceed 1,
    /// because the wait releases the slab before the next copy takes one, while
    /// the deferred boundary reaches the number of staged inputs. Read only by
    /// the multi-input gate, so it is `#[cfg(test)]`-accessed like the other
    /// device counters.
    cross_inflight_peak: usize,
}

/// F5: one pinned host slab of the async D2H staging pool (see
/// [`CudaBackend::cross_slabs`]).
struct CrossSlab {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
    in_use: bool,
}

/// F5: one in-flight cross-backend staging copy, device → host.
struct CrossPending {
    uid: u64,
    node: NodeId,
    /// The destination staging buffer — the host-side buffer the consumer reads.
    dst: BufRef,
    /// Index into [`CudaBackend::cross_slabs`] holding this copy's bytes.
    slab: usize,
    bytes: usize,
    /// Recorded after the `cudaMemcpyAsync`; waited on by `await_cross`.
    event: *mut std::ffi::c_void,
}

/// An instantiated CUDA Graph exec with its capture identity.
///
/// #153 added `kv_layout`: the recorded kernels were instantiated for one layout
/// (`store_kv_f16` vs `store_kv_q8_0`, the layout-tagged attention), so replaying the
/// exec for a backend whose tag changed would run the wrong kernel over the regions.
/// The lookup refuses a mismatched tag exactly like a changed `pool_gen` — destroy the
/// exec and re-warm — so the identity is (uid, range, pool_gen, kv_layout).
struct CapturedGraph {
    exec: *mut std::ffi::c_void,
    uid: u64,
    range: (usize, usize),
    pool_gen: u64,
    kv_layout: i32,
    /// #1200: the nkv regime constraint the recorded launches embody — bit 0
    /// set when a captured `nt == 1` split-attention node launched the
    /// incumbent only, bit 1 when it launched the hybrid only (`0` = every
    /// constrained node was recorded with both siblings, or there was none).
    /// The D3-4 L1 dispatch picks its live kernel from `positions[0]` on the
    /// device, so a graph recorded under one regime replays the wrong sibling
    /// once the positions bound crosses [`crate::cuda::H4W_MIN_NKV`];
    /// `graph_replay_step` refuses a mismatch exactly like a changed `kv_layout`
    /// (#153) and re-captures under the new regime. The dual dispatch covers
    /// f16 KV (#1200) and packed q8_0 KV (#1201).
    attn_regime: u8,
    /// [#758] retention lease on the weight registry. The recorded kernels hold
    /// raw weight pointers, so while this exec can still be replayed a model drop
    /// must retain (not free) the weights it referenced; dropping the lease is
    /// what reaps them. Held only for its `Drop` — the exec's own field is `exec`.
    #[cfg_attr(not(test), allow(dead_code))] // held only for its Drop: ADR-0078
    lease: crate::cuda::CaptureLease,
}

/// #1200: the decode nkv regime implied by a `positions` bound (`max(position)
/// + 1`, the #862 plane-row hint). 0 = unknown (dual self-gating launch), 1 =
/// incumbent only (`rows < H4W_MIN_NKV`), 2 = hybrid only (`rows >=
/// H4W_MIN_NKV`). At `nt == 1` causal decode the bound equals `nkv` exactly.
pub(crate) fn attn_regime_for_rows(rows: usize) -> i32 {
    if rows == 0 {
        crate::cuda::ATTN_REGIME_DUAL
    } else if rows >= crate::cuda::H4W_MIN_NKV {
        crate::cuda::ATTN_REGIME_HYBRID
    } else {
        crate::cuda::ATTN_REGIME_INCUMBENT
    }
}

/// #1200: the captured-graph constraint bit for one launch regime.
pub(crate) fn attn_regime_constraint(regime: i32) -> u8 {
    match regime {
        crate::cuda::ATTN_REGIME_INCUMBENT => 1,
        crate::cuda::ATTN_REGIME_HYBRID => 2,
        _ => 0,
    }
}

/// #1200: whether a captured graph's regime constraint still matches the
/// current forward's `positions` bound. A capture with no constraint launched
/// both siblings (or has no dual-dispatched node) and is valid for any nkv; an
/// incumbent-only capture is valid while the bound keeps the incumbent live
/// (`1 <= rows < H4W_MIN_NKV`); a hybrid-only capture is valid only while the
/// bound keeps the hybrid live (`rows >= H4W_MIN_NKV`). Both bits set cannot
/// come from one positions hint (every constrained node reads the same hint),
/// so it is refused rather than guessed.
pub(crate) fn attn_regime_captured_ok(captured: u8, current: i32) -> bool {
    match captured {
        0 => true,
        1 => current == crate::cuda::ATTN_REGIME_INCUMBENT,
        2 => current == crate::cuda::ATTN_REGIME_HYBRID,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphMode {
    /// Capture/replay allowed.
    Enabled,
    /// Forced off (`MINFER_NO_CUDA_GRAPH=1`) or disabled after a failure.
    Disabled,
}

// SAFETY: CudaBuf holds raw device pointers that are only dereferenced by the
// GPU; the backend is only mutated through &mut self (allocator/scheduler).
// Same reasoning as metal_backend.rs's unsafe Send/Sync.
unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    /// #878 step 4: the preparation-time answer to "may the fused A producer run
    /// for this node?". Computed once per graph from the topology (see
    /// `ComputeGraph::fused_a_is_transposed_only`) — the execute path has no graph
    /// handle, so the decision is carried here as inert data.
    pub(crate) fn set_fused_a_map(&mut self, graph: &crate::graph::ComputeGraph) {
        self.fused_a_transposed = graph
            .nodes
            .iter()
            // #1189: only the two-input form is the decode residual-add fused
            // producer (it executes on its own arm above); it is not a prefill
            // producer and has a residual-window consumer, so it must never
            // enter the prefill fused-A maps. SwiGLU is two-input by nature.
            .filter(|n| match n.op {
                crate::graph::ops::Op::RmsNorm { .. } => n.src.len() == 1,
                _ => true,
            })
            .filter(|n| {
                matches!(
                    n.op,
                    crate::graph::ops::Op::RmsNorm { .. } | crate::graph::ops::Op::SwiGLU
                )
            })
            .filter(|n| {
                graph.fused_a_is_transposed_only(n.id)
                    || self.legacy_raw_group_ready(graph, n.id)
                    || self.legacy_mixed_window_ready(graph, n.id)
            })
            .map(|n| n.id)
            .collect();
        // #1013: the strict K-quant mode-2 window. `fused_a_transposed` stays
        // the loose mode-1 query; this subset is the only set allowed to skip
        // the f32 output write. It reuses the direct/contiguous query added in
        // #1006 and adds the consumer-readiness conditions the old proof
        // omitted: same CUDA backend, plain non-transposed MatMul, NB-BT
        // weight type, registered weight, and the producer not being a graph
        // output. Producers outside it keep mode 1 (which writes the f32).
        self.fused_a_kquant_skip = self
            .fused_a_transposed
            .iter()
            .copied()
            .filter(|&id| !graph.outputs.contains(&id))
            .filter(|&id| {
                let Some(consumers) = graph.direct_matmul_consumer_window(id) else {
                    return false;
                };
                consumers
                    .iter()
                    .all(|&cid| self.kquant_skip_consumer_ready(graph, cid))
            })
            .collect();
        self.fused_a_q80 = graph
            .nodes
            .iter()
            .filter(|n| match n.op {
                // #1189: see `fused_a_transposed` (SwiGLU is two-input).
                crate::graph::ops::Op::RmsNorm { .. } => n.src.len() == 1,
                _ => true,
            })
            .filter(|n| {
                matches!(
                    n.op,
                    crate::graph::ops::Op::RmsNorm { .. }
                        | crate::graph::ops::Op::SwiGLU
                        | crate::graph::ops::Op::Attn { .. }
                )
            })
            .filter(|n| graph.fused_a_is_q80_only(n.id))
            .map(|n| n.id)
            .collect();
        // #1081/#1084: attention-output pad40_t fusion. The mode-1 map is the
        // union of two strict direct/contiguous windows, both non-output:
        //   * whole-256: every consumer is an eligible K-quant/legacy raw-NB
        //     MatMul with `in_dim == n_head*hd` (also the only skip-eligible set);
        //   * tail (#1084): every consumer is a legacy raw-NB MatMul with
        //     `in_dim == dim` and `dim % 32 == 0 && dim % 256 != 0` (e.g.
        //     0.5B hidden 896) — mode 1 only, never skip.
        // Anything outside keeps ordinary attention + the standalone prepass.
        let mut pad40_mode1 = std::collections::HashSet::new();
        let mut pad40_skip = std::collections::HashSet::new();
        if crate::config::get().mmq_raw_kd == 8 {
            for n in &graph.nodes {
                if !matches!(n.op, crate::graph::ops::Op::Attn { .. })
                    || graph.outputs.contains(&n.id)
                {
                    continue;
                }
                let dim = match &n.meta {
                    NodeMeta::Attn(m) => m.n_head * m.hd,
                    _ => continue,
                };
                if dim % 256 == 0 {
                    let Some(consumers) = graph.direct_matmul_consumer_window(n.id) else {
                        continue;
                    };
                    let ready = consumers.iter().all(|&cid| {
                        let NodeMeta::MatMul(m) = &graph.node(cid).meta else {
                            return false;
                        };
                        m.in_dim == dim && self.kquant_skip_consumer_ready(graph, cid)
                    });
                    if ready {
                        pad40_mode1.insert(n.id);
                        pad40_skip.insert(n.id);
                    }
                } else if dim % 32 == 0 && self.legacy_tail_window_ready(graph, n.id, dim) {
                    // Tail never enters pad40_skip: padded tail chunks must
                    // never be handed to a dead-write skip consumer window.
                    pad40_mode1.insert(n.id);
                }
            }
        }
        self.fused_a_pad40 = pad40_mode1;
        self.fused_a_pad40_skip = pad40_skip;
        // #1185: decode attention-output pad40 fusion. The nt == 1 combine
        // writes the pad40 plane beside its f32 `o` row and records it in the
        // MmqCache; the following `attn_output` MatMul hits it instead of
        // launching `quantize_q8_0_pad40`. Eligibility is the strict
        // direct/contiguous consumer window: every consumer is a CUDA
        // non-transposed MatMul on `n_head*hd` whose weight type/geometry
        // takes a pad40 decode-MMVQ arm, `hd` is whole warps (`% 32 == 0`), and
        // the attention node is not a graph output. Runtime `nt == 1` and
        // `MINFER_NO_DECODE_A_FUSE=1` are checked at dispatch.
        self.decode_attn_pad40 = graph
            .nodes
            .iter()
            .filter(|n| matches!(n.op, crate::graph::ops::Op::Attn { .. }))
            .filter(|n| !graph.outputs.contains(&n.id))
            .filter(|n| {
                let NodeMeta::Attn(m) = &n.meta else {
                    return false;
                };
                if m.hd < 32 || m.hd > 1024 || m.hd % 32 != 0 {
                    return false;
                }
                let dim = m.n_head * m.hd;
                let Some(consumers) = graph.direct_matmul_consumer_window(n.id) else {
                    return false;
                };
                consumers.iter().all(|&cid| {
                    let cn = graph.node(cid);
                    if cn.backend != Some(BackendTag::CUDA) {
                        return false;
                    }
                    if !matches!(&cn.op, Op::MatMul { transpose_b: false }) {
                        return false;
                    }
                    let NodeMeta::MatMul(cm) = &cn.meta else {
                        return false;
                    };
                    cm.in_dim == dim
                        && self
                            .state
                            .decode_mmvq_pad40_ready(cm.weight_ttype, cm.out_dim, dim)
                })
            })
            .map(|n| n.id)
            .collect();
        // #1006/#1121: skip-write subset, narrower than the mode-1 query above:
        // direct MatMul-only contiguous CUDA consumers whose q8_0 weights are
        // panel-ready (registered pad48 plane, or the raw-panel fallback when no
        // plane was admitted). The runtime gate (mode 2, window readers off,
        // legacy prefill off) is applied at dispatch.
        self.fused_a_q80_panel = graph
            .nodes
            .iter()
            .filter(|n| self.fused_a_q80.contains(&n.id))
            // A producer whose f32 output is a graph output has an external
            // reader; skip-write would hand that caller an unwritten buffer.
            // Mode 1 writes it, so this restriction belongs only here.
            .filter(|n| !graph.outputs.contains(&n.id))
            .filter(|n| {
                let Some(consumers) = graph.direct_matmul_consumer_window(n.id) else {
                    return false;
                };
                consumers
                    .iter()
                    .all(|&cid| self.q80_panel_consumer_ready(graph, cid))
            })
            .map(|n| n.id)
            .collect();
    }

    /// #1013/#1022/#1072: is `cid` a CUDA K-quant or legacy MatMul that will
    /// consume the fused producer's transposed plane through the NB-BT path?
    /// Mirrors [`Self::q80_panel_consumer_ready`]: a non-CUDA, transposed-B,
    /// wrong-type, non-256-input or unregistered consumer forbids skipping the
    /// producer's f32 output. Q5_K joins Q4_K/Q6_K here now that its raw-NB arm
    /// exists, but only while its own raw-NB gate is on.
    fn kquant_skip_consumer_ready(&self, graph: &crate::graph::ComputeGraph, cid: NodeId) -> bool {
        let cn = graph.node(cid);
        if cn.backend != Some(BackendTag::CUDA) {
            return false;
        }
        if !matches!(&cn.op, Op::MatMul { transpose_b: false }) {
            return false;
        }
        let NodeMeta::MatMul(m) = &cn.meta else {
            return false;
        };
        let is_kquant = matches!(
            m.weight_ttype,
            crate::tensor::TensorType::Q4_K | crate::tensor::TensorType::Q6_K
        );
        let is_q5k = m.weight_ttype == crate::tensor::TensorType::Q5_K;
        let is_legacy = matches!(
            m.weight_ttype,
            crate::tensor::TensorType::Q4_0
                | crate::tensor::TensorType::Q4_1
                | crate::tensor::TensorType::Q5_0
                | crate::tensor::TensorType::Q5_1
        );
        if !is_kquant && !is_q5k && !is_legacy {
            return false;
        }
        if is_q5k {
            let cfg = crate::config::get();
            if !(cfg.mmq_q5k_nb
                && cfg.mmq_raw
                && cfg.mmq_raw_nb
                && cfg.mmq_a_transpose
                && cfg.mmq_raw_kd == 8)
            {
                return false;
            }
        }
        if is_legacy {
            let cfg = crate::config::get();
            if !(cfg.mmq_legacy_nb
                && cfg.mmq_raw
                && cfg.mmq_raw_nb
                && cfg.mmq_a_transpose
                && cfg.mmq_raw_kd == 8)
            {
                return false;
            }
        }
        if m.in_dim == 0 || m.in_dim % 256 != 0 {
            return false;
        }
        self.state.get_weight_ptr(&m.weight_name).is_some()
    }

    /// Legacy raw-NB gates shared by the loose mode-1 group query and the
    /// strict #1084 tail attention window.
    fn legacy_raw_gates_on() -> bool {
        let cfg = crate::config::get();
        cfg.mmq_legacy_nb
            && cfg.mmq_raw
            && cfg.mmq_raw_nb
            && cfg.mmq_a_transpose
            && cfg.mmq_raw_kd == 8
    }

    /// Is `cid` a CUDA non-transposed MatMul whose legacy raw-NB weight
    /// (Q4_0/Q4_1/Q5_0/Q5_1) is registered and has a whole-32-value-block
    /// input? This is the single-consumer predicate shared by the loose
    /// mode-1 `legacy_raw_group_ready` query (which also matches the type
    /// returned by its `matmul_consumers` traversal) and the strict #1084 tail
    /// window; callers own the legacy gate check.
    fn legacy_raw_consumer_ready(&self, graph: &crate::graph::ComputeGraph, cid: NodeId) -> bool {
        let cn = graph.node(cid);
        if cn.backend != Some(BackendTag::CUDA) {
            return false;
        }
        if !matches!(&cn.op, Op::MatMul { transpose_b: false }) {
            return false;
        }
        let NodeMeta::MatMul(m) = &cn.meta else {
            return false;
        };
        if !matches!(
            m.weight_ttype,
            crate::tensor::TensorType::Q4_0
                | crate::tensor::TensorType::Q4_1
                | crate::tensor::TensorType::Q5_0
                | crate::tensor::TensorType::Q5_1
        ) {
            return false;
        }
        m.in_dim > 0 && m.in_dim % 32 == 0 && self.state.get_weight_ptr(&m.weight_name).is_some()
    }

    /// #1084: strict direct/contiguous tail window for an attention producer.
    /// Every direct consumer must be an eligible CUDA legacy raw-NB MatMul
    /// with `in_dim == dim`, and `dim` is a non-256 whole-32-block width (e.g.
    /// 0.5B hidden 896). This is mode-1 only: tail nodes never enter
    /// `fused_a_pad40_skip`.
    fn legacy_tail_window_ready(
        &self,
        graph: &crate::graph::ComputeGraph,
        id: NodeId,
        dim: usize,
    ) -> bool {
        if !Self::legacy_raw_gates_on() {
            return false;
        }
        let Some(consumers) = graph.direct_matmul_consumer_window(id) else {
            return false;
        };
        consumers.iter().all(|&cid| {
            let NodeMeta::MatMul(m) = &graph.node(cid).meta else {
                return false;
            };
            m.in_dim == dim && self.legacy_raw_consumer_ready(graph, cid)
        })
    }

    /// #1022 phase 2: is `id` a producer whose MatMul consumers all take the
    /// legacy raw-NB path (Q4_0/Q4_1/Q5_0/Q5_1)? Mode-1 producer fusion writes
    /// the transposed q8_0 A plane beside the f32 output, so the following
    /// legacy NB-BT GEMM skips its own `quantize_q8_0_pad40_t` prepass.
    /// #1074: tail shapes (whole 32-value blocks, e.g. hidden 896) are
    /// admitted too — the fused producer writes the same padded `nchunk_pad`
    /// plane the standalone prepass writes, and the raw kernel's tail
    /// staging only reads the valid blocks. Mode 2 stays whole-256: the
    /// consumer skip gate and the weight-registration gate still require it,
    /// so a tail producer always runs mode 1 (f32 output written).
    /// Consumers that fall back to the generic/native path ignore the plane;
    /// the f32 output is still written in mode 1. The map is only widened when
    /// the legacy raw gate is on and every consumer is an eligible CUDA
    /// MatMul; pure Q8_0 groups keep their existing producer choice, and mixed
    /// legacy+Q8_0 groups enter through the separate strict
    /// [`Self::legacy_mixed_window_ready`] window (#1087).
    ///
    /// This loose mode-1 query (the `matmul_consumers` traversal and the
    /// absence of a producer-output filter) is deliberately preserved for
    /// RMSNorm/SwiGLU; attention uses [`Self::legacy_tail_window_ready`] instead.
    fn legacy_raw_group_ready(&self, graph: &crate::graph::ComputeGraph, id: NodeId) -> bool {
        if !Self::legacy_raw_gates_on() {
            return false;
        }
        let consumers = graph.matmul_consumers(id);
        !consumers.is_empty()
            && consumers.iter().all(|&(cid, ttype)| {
                matches!(
                    ttype,
                    Some(
                        crate::tensor::TensorType::Q4_0
                            | crate::tensor::TensorType::Q4_1
                            | crate::tensor::TensorType::Q5_0
                            | crate::tensor::TensorType::Q5_1
                    )
                ) && self.legacy_raw_consumer_ready(graph, cid)
            })
    }

    /// #1087: mode-1-only strict producer window for a mixed legacy+Q8_0
    /// consumer group (Qwen2.5-0.5B HF Q4_K_M/Q5_K_M `attn_norm`: q/k legacy,
    /// v Q8_0). The fused producer writes the f32 output (which the Q8_0
    /// consumers keep reading through their existing panel/native path) and
    /// the transposed pad40_t plane (which the legacy raw-NB consumers read
    /// from `MmqCache`).
    ///
    /// Every direct consumer must be a CUDA non-transposed MatMul in the
    /// immediately following contiguous window, with a registered weight and
    /// `in_dim == dim`. Consumer types must be legacy raw-NB or Q8_0, with at
    /// least one of each. Legacy consumers must all precede the Q8_0 ones:
    /// the Q8_0 path overwrites the MmqCache with its swz plane, so a legacy
    /// consumer after it would miss the producer's transposed entry and launch
    /// a standalone prepass (the producer's plane would be wasted).
    ///
    /// Never skip-eligible: the Q8_0 consumers read the f32 output, and
    /// `kquant_skip_consumer_ready` rejects them, so `fused_a_kquant_skip`
    /// cannot contain a mixed node and `kquant_producer_mode` degrades any
    /// mode-2 request to mode 1. Pure legacy and pure Q8_0 groups keep their
    /// existing maps unchanged.
    fn legacy_mixed_window_ready(&self, graph: &crate::graph::ComputeGraph, id: NodeId) -> bool {
        if !Self::legacy_raw_gates_on() {
            return false;
        }
        let dim = graph.node(id).out_shape[0];
        if dim == 0 || dim % 32 != 0 {
            return false;
        }
        let Some(consumers) = graph.direct_matmul_consumer_window(id) else {
            return false;
        };
        let mut saw_legacy = false;
        let mut saw_q80 = false;
        for &cid in &consumers {
            let cn = graph.node(cid);
            if cn.backend != Some(BackendTag::CUDA) {
                return false;
            }
            if !matches!(&cn.op, Op::MatMul { transpose_b: false }) {
                return false;
            }
            let NodeMeta::MatMul(m) = &cn.meta else {
                return false;
            };
            if m.in_dim != dim || self.state.get_weight_ptr(&m.weight_name).is_none() {
                return false;
            }
            match m.weight_ttype {
                crate::tensor::TensorType::Q4_0
                | crate::tensor::TensorType::Q4_1
                | crate::tensor::TensorType::Q5_0
                | crate::tensor::TensorType::Q5_1 => {
                    if saw_q80 || !self.legacy_raw_consumer_ready(graph, cid) {
                        return false;
                    }
                    saw_legacy = true;
                }
                crate::tensor::TensorType::Q8_0 => saw_q80 = true,
                _ => return false,
            }
        }
        saw_legacy && saw_q80
    }

    /// #1006/#1121: is `cid` a CUDA q8_0 MatMul whose weight takes the panel
    /// route? A registered pad48 plane uses the padded panel; a planeless weight
    /// uses the raw-panel fallback (#1070), the same wide schedule and swz-cache
    /// consumer. The runtime skip gate carries MMQ/panel/mode-2/reader checks.
    fn q80_panel_consumer_ready(&self, graph: &crate::graph::ComputeGraph, cid: NodeId) -> bool {
        let cn = graph.node(cid);
        if cn.backend != Some(BackendTag::CUDA) {
            return false;
        }
        if !matches!(&cn.op, Op::MatMul { transpose_b: false }) {
            return false;
        }
        let NodeMeta::MatMul(m) = &cn.meta else {
            return false;
        };
        if m.weight_ttype != crate::tensor::TensorType::Q8_0 || m.in_dim == 0 || m.in_dim % 256 != 0
        {
            return false;
        }
        let Some(_wptr) = self.state.get_weight_ptr(&m.weight_name) else {
            return false;
        };
        // #1121: pad48 plane -> padded panel; planeless -> raw fallback.
        // The runtime skip gate decides whether the panel route is active.
        true
    }

    /// Whether the fused A producer may run for `node` in mode 1: every consumer
    /// reads the transposed `_t` plane (K-quant/legacy), or the strict #1087
    /// mixed legacy+Q8_0 window holds (legacy reads the plane, Q8_0 reads f32).
    #[inline]
    pub(crate) fn fused_a_ok(&self, node: usize) -> bool {
        self.fused_a_transposed.contains(&node)
    }

    /// Whether the q8_0 panel-A fused producer may run for `node` (only when
    /// every consumer is an 8-bit q8_0 MatMul).
    #[inline]
    pub(crate) fn fused_a_q80_ok(&self, node: usize) -> bool {
        self.fused_a_q80.contains(&node)
    }

    /// #1081/#1084: whether the attention output may fuse the pad40_t plane in
    /// mode 1 (whole-256 strict window or the legacy-only tail window).
    #[inline]
    pub(crate) fn fused_a_pad40_ok(&self, node: usize) -> bool {
        self.fused_a_pad40.contains(&node)
    }

    /// #1084: whether `node` may skip its f32 output on the pad40 path: only
    /// whole-256 strict-window nodes are in this subset; tail nodes are
    /// mode-1 only. The runtime mode/window-reader gate is applied separately.
    #[inline]
    pub(crate) fn fused_a_pad40_skip_ok(&self, node: usize) -> bool {
        self.fused_a_pad40_skip.contains(&node)
    }

    /// #1185: whether the decode (nt == 1) attention output may fuse its pad40
    /// plane into `gqa_attn_split_combine`.
    #[inline]
    pub(crate) fn decode_attn_pad40_ok(&self, node: usize) -> bool {
        self.decode_attn_pad40.contains(&node)
    }

    /// #1200: the host-side nkv regime for one `nt == 1` decode split-attention
    /// node.
    ///
    /// Only the causal `hd == 128` path has the D3-4 L1 dual launch (f16 KV
    /// since #1200, packed q8_0 KV since #1201), and only there does the
    /// announced positions bound equal `nkv` (`positions[0] + 1`): an explicit
    /// window (`attn_span` / `kv_map`) is driven by its own span/kv-map data,
    /// and the f32 launcher ignores the regime. A zero bound ("no positions
    /// fill yet") therefore means "unknown" and keeps the dual self-gating
    /// launch.
    ///
    /// The bound is the scalar `positions_rows` that `fill_input_i32`
    /// announces through `note_plane_rows` for every `positions` fill, not a
    /// per-buffer lookup: a positions input is I32, so the allocator assigns it
    /// to the CPU backend and the CUDA Attn node reads a **cross-backend
    /// staging buffer** (`BufRef::id` is that staging copy, not the input's
    /// buffer). The scalar is refreshed before every forward and is what the
    /// replay check below reads too, so capture and replay agree by
    /// construction.
    fn decode_attn_regime(&self, hd: usize, windowed: bool) -> i32 {
        let layout = self.kv_layout();
        let dual_dispatch =
            layout == crate::cuda::KV_LAYOUT_F16 || layout == crate::cuda::KV_LAYOUT_Q8_0;
        if windowed || hd != 128 || !dual_dispatch {
            return crate::cuda::ATTN_REGIME_DUAL;
        }
        attn_regime_for_rows(self.positions_rows)
    }

    /// #1006: whether the strict skip-write window holds for `node` (see
    /// [`Self::fused_a_q80_panel`]). The runtime mode/window-reader gate is
    /// separate (`mmq_q80_swz_skip_f32_enabled`).
    #[inline]
    pub(crate) fn fused_a_q80_panel_ok(&self, node: usize) -> bool {
        self.fused_a_q80_panel.contains(&node)
    }

    /// #1013: whether `node`'s K-quant producer is in the strict mode-2
    /// skip-write window (see [`Self::fused_a_kquant_skip`]).
    #[inline]
    pub(crate) fn fused_a_kquant_skip_ok(&self, node: usize) -> bool {
        self.fused_a_kquant_skip.contains(&node)
    }

    /// #1013: effective K-quant producer mode for `node`: 0 = unfused,
    /// 1 = fused + f32 output (mode 1), 2 = fused + skip-write (mode 2). The
    /// global policy decides whether mode 2 is requested; the strict window is
    /// required per node, so a mode-2 request outside it falls back to mode 1.
    fn kquant_producer_mode(&self, node: usize) -> u8 {
        let requested = self.state.mmq_a_fuse_mode();
        if requested == 0 || !self.fused_a_ok(node) {
            return 0;
        }
        if requested == 2 && self.fused_a_kquant_skip_ok(node) {
            2
        } else {
            1
        }
    }

    /// #1084: effective pad40 attention producer mode for `node`: 0 = unfused,
    /// 1 = fused + f32 output (mode 1), 2 = fused + skip-write (mode 2). A
    /// global mode-2 request only selects skip for nodes in the whole-256
    /// strict skip subset, so tail nodes always fall back to mode 1 (f32
    /// output written). The dispatch still owns the runtime prefill gates
    /// (nt > 16, causal, hd 64/128, dim % 32 == 0, kd == 8).
    fn pad40_producer_mode(&self, node: usize) -> u8 {
        let requested = self.state.mmq_a_fuse_mode();
        if requested == 0 || !self.fused_a_pad40_ok(node) {
            return 0;
        }
        if requested == 2 && self.fused_a_pad40_skip_ok(node) {
            2
        } else {
            1
        }
    }
}

impl CudaBackend {
    /// #153: build a backend whose kernels address the KV regions in `layout`
    /// (`crate::cuda::KV_LAYOUT_*`). `GraphAllocator::enable_cuda` derives it from
    /// the engine's resolved `KvFormat` (`cuda::layout_of`), so the tag is per
    /// engine and never a process global.
    pub fn with_layout(kv_layout: i32) -> Option<Self> {
        let state = crate::cuda::CudaState::get()?;
        // Issue #188: the backend's own stream. A device that cannot give us one
        // gives us no backend (every path here is stream-scoped).
        let stream = state.create_stream();
        if stream.is_null() {
            return None;
        }
        let graphs_mode = if !crate::config::get().cuda_graph {
            GraphMode::Disabled
        } else {
            GraphMode::Enabled
        };
        let prefill_capture = crate::config::get().prefill_capture;
        // #218: the warmup count is 3 in every real build; the `MINFER_TEST_*`
        // seam exists only so a gate can force capture onto the first run (which
        // drives the >48 KiB smem opt-in into the window — the mutation arm).
        #[cfg(test)]
        let capture_warmup = crate::config::get().capture_warmup.unwrap_or(3);
        #[cfg(not(test))]
        let capture_warmup = 3u32;
        Some(Self {
            state,
            stream,
            pool: Vec::new(),
            free: Vec::new(),
            pool_gen: 0,
            positions_rows: 0,
            capture_attn_regime: 0,
            kv_stage_bytes: 0,
            pos_scratch: std::collections::HashMap::new(),
            pos_memo: std::collections::HashMap::new(),
            exec_gen: 0,
            #[cfg(test)]
            pos_memo_enabled: true,
            #[cfg(test)]
            pos_conversions: 0,
            graph_execs: Vec::new(),
            graph_runs: std::collections::HashMap::new(),
            fused_a_transposed: std::collections::HashSet::new(),
            decode_attn_pad40: std::collections::HashSet::new(),
            fused_a_kquant_skip: std::collections::HashSet::new(),
            fused_a_q80: std::collections::HashSet::new(),
            fused_a_pad40: std::collections::HashSet::new(),
            fused_a_pad40_skip: std::collections::HashSet::new(),
            fused_a_q80_panel: std::collections::HashSet::new(),
            capturing: None,
            graphs_mode,
            prefill_capture,
            capture_warmup,
            kv_layout,
            cap: crate::cuda::CaptureStaging::new(),
            cross_slabs: Vec::new(),
            cross_pending: Vec::new(),
            blocking_readbacks: std::sync::atomic::AtomicU64::new(0),
            stream_syncs: std::sync::atomic::AtomicU64::new(0),
            cross_inflight_peak: 0,
        })
    }

    /// Issue #188: bind this backend's stream to the calling thread for the
    /// lifetime of the returned guard. Every device operation this backend
    /// performs starts with `let _bound = self.bind();`, after which
    /// `CudaState::stream()` (and everything built on it: launchers,
    /// `cudaMemcpyAsync` staging, events, capture/replay, `synchronize`) answers
    /// with **this instance's** stream.
    fn bind(&self) -> crate::cuda::StreamBinding {
        crate::cuda::bind_stream(self.stream)
    }

    /// The stream this backend issues its device work on (test introspection +
    /// the #188 concurrency gate's "two engines really do hold two streams" arm).
    /// Test-only (#238): driven by `graph::cuda_backend::tests::capture::cuda_capture_abort_on_error`; `#[cfg(test)]` keeps it out of production builds.
    #[cfg(test)]
    pub(crate) fn device_stream(&self) -> *mut std::ffi::c_void {
        self.stream
    }

    /// #862/#1200: record the causal prefill window bound the host just filled
    /// for `positions` (`max(position) + 1`).
    ///
    /// Called from `GraphAllocator::fill_input_i32` — the one place positions
    /// become graph data — so the value is always refreshed before the forward
    /// that reads it. It is an **upper bound** on every row the causal staging
    /// reads (`kv_end` is `bound[last_t] + 1`, and the staging only ever walks
    /// forward from zero), which is what makes a plane sized from it complete.
    ///
    /// Two consumers read the scalar: the causal prefill's packed staging plane
    /// (#862) and the replay-time attention regime (#1200). There is
    /// deliberately no per-buffer key (#1202): `positions` is I32 and reaches
    /// the CUDA Attn node as a cross-backend staging copy whose buffer id is
    /// not the positions node id, so a per-buffer map missed in every rebuilt
    /// model graph. A non-causal window (`attn_span` / `kv_map`) is not
    /// announced — its bound is the span data — so a windowed attention keeps
    /// the arena-sized plane, as before.
    pub fn note_plane_rows(&mut self, rows: usize) {
        self.positions_rows = rows;
    }

    /// #862: this backend's staging-plane bytes, read on the bound stream.
    /// Test-only (#238): the memory claim is a claim about an allocation.
    #[cfg(test)]
    pub(crate) fn kv_stage_bytes_for_test(&self) -> usize {
        let _bound = self.bind();
        self.state.kv_stage_bytes_on(self.stream)
    }

    /// #862: free this backend's staging plane and forget its size, so a gate
    /// starts from zero and asserts the size *its* forward asked for rather than a
    /// high-water mark left by an earlier test. Test-only (#238); safe because no
    /// captured graph references the plane in a test process (a captured prefill
    /// would need a repeated identical prefill, and the gates that capture do not
    /// run a packed one).
    #[cfg(test)]
    pub(crate) fn reset_kv_stage_for_test(&mut self) {
        let _bound = self.bind();
        self.state.release_kv_stage_on(self.stream);
        self.kv_stage_bytes = 0;
        self.pool_gen += 1;
    }

    /// Pool generation counter (CUDA Graph replay invalidation, Phase 7d).
    /// Test-only (#238): driven by `graph::alloc::tests::a_rebuild_does_not_touch_the_device_pool`; `#[cfg(test)]` keeps it out of production builds.
    #[cfg(test)]
    pub(crate) fn pool_gen(&self) -> u64 {
        self.pool_gen
    }

    /// Number of captured graphs currently held (test introspection).
    #[cfg(test)]
    fn captured_count(&self) -> usize {
        self.graph_execs.len()
    }

    /// The layouts of the held execs, oldest first (test introspection for #153's
    /// captured-graph identity).
    #[cfg(test)]
    fn captured_layouts(&self) -> Vec<i32> {
        self.graph_execs.iter().map(|g| g.kv_layout).collect()
    }

    /// The `attn_regime` masks of the held execs, oldest first (#1200 capture
    /// identity introspection).
    #[cfg(test)]
    fn captured_attn_regimes(&self) -> Vec<u8> {
        self.graph_execs.iter().map(|g| g.attn_regime).collect()
    }

    /// #153: set the KV layout this backend's kernels address. The allocator calls it
    /// on every forward with the engine's resolved format (idempotent in steady
    /// state), so the tag follows the engine rather than a process global.
    ///
    /// A **change** invalidates every captured graph: each exec was instantiated for
    /// the old tag (`store_kv_f16` vs `store_kv_q8_0`, the layout-tagged attention) and
    /// reporting it up to date would replay the wrong kernel. The warmup counter is
    /// dropped too, so the next runs re-warm and re-capture under the new tag — the
    /// [`CapturedGraph::kv_layout`] check in `graph_replay_step` is the second line of
    /// defence.
    pub fn set_kv_layout(&mut self, layout: i32) {
        if self.kv_layout == layout {
            return;
        }
        self.kv_layout = layout;
        self.graph_execs.clear();
        self.graph_runs.clear();
    }

    /// The `KvFormat` this backend's regions store (the registry's `kv_format`
    /// hook, C5's session header). The tag is set from the engine's resolved format,
    /// so this is the engine's answer, not a process-wide one.
    /// Test-only (#238): driven by `graph::alloc::tests::set_kv_format_stamps_the_cuda_layout_per_engine`; `#[cfg(test)]` keeps it out of production builds.
    #[cfg(test)]
    pub(crate) fn kv_format(&self) -> super::kvformat::KvFormat {
        crate::cuda::format_of(self.kv_layout)
    }

    #[cfg(test)]
    /// 8b: flip the per-instance KV element type (device tests exercise both
    /// f32/f16 layouts in one process).
    pub(crate) fn set_kv_f16_for_test(&mut self, f16: bool) {
        self.set_kv_layout(if f16 {
            crate::cuda::KV_LAYOUT_F16
        } else {
            crate::cuda::KV_LAYOUT_F32
        });
    }

    #[cfg(test)]
    /// C4 S2b: the packed layout, per instance (same reason as
    /// [`Self::set_kv_f16_for_test`]).
    pub(crate) fn set_kv_q8_for_test(&mut self) {
        self.set_kv_layout(crate::cuda::KV_LAYOUT_Q8_0);
    }

    #[cfg(test)]
    /// Any layout, per instance — the three-way gates (`cuda_map_window_*`) sweep
    /// f32/f16/q8_0 through one backend.
    pub(crate) fn set_kv_layout_for_test(&mut self, layout: i32) {
        self.set_kv_layout(layout);
    }

    /// The KV layout tag this backend addresses its regions in.
    pub(crate) fn kv_layout(&self) -> i32 {
        self.kv_layout
    }

    /// Bytes one KV cell occupies on this backend's device region — the stride
    /// every kernel is given. f32 is `nkt * 4`, f16 `nkt * 2`, Q8_0 the word-padded
    /// packed width (`KvFormat::Q8_0.row_bytes(nkt)`).
    fn kv_row_bytes(&self, nkt: usize) -> usize {
        use super::kvformat::KvFormat;
        match self.kv_layout {
            crate::cuda::KV_LAYOUT_Q8_0 => KvFormat::Q8_0.row_bytes(nkt),
            crate::cuda::KV_LAYOUT_F16 => nkt * 2,
            _ => nkt * 4,
        }
    }

    /// #144 item 1: the fused decode QKV epilogue, dispatched on the KV layout.
    /// f32/f16 write one element per thread (`attn_bias_rope_store`); a packed
    /// cell needs whole Q8_0 blocks, so it takes the block-owning kernel
    /// (`attn_bias_rope_store_q8_0`), which quantizes with the store's own
    /// quantizer and writes the same bytes the unfused chain does.
    #[allow(clippy::too_many_arguments)]
    fn fused_qkv_epilogue(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        bq: *mut std::ffi::c_void,
        bk: *mut std::ffi::c_void,
        bv: *mut std::ffi::c_void,
        kv_k: *mut std::ffi::c_void,
        kv_v: *mut std::ffi::c_void,
        nqt: usize,
        nkt: usize,
        hd: usize,
        freq_base: f32,
        freq_scale: f32,
        freqs: &crate::vec_ops::RopeFreqs,
        positions: *mut std::ffi::c_void,
        cells: *mut std::ffi::c_void,
    ) {
        if self.kv_layout == crate::cuda::KV_LAYOUT_Q8_0 {
            self.state.attn_bias_rope_store_q8_0(
                q,
                k as *const std::ffi::c_void,
                v as *const std::ffi::c_void,
                bq,
                bk,
                bv,
                kv_k,
                kv_v,
                nqt,
                nkt,
                hd,
                freq_base,
                freq_scale,
                *freqs,
                positions,
                cells,
                self.kv_row_bytes(nkt),
            );
        } else {
            self.state.attn_bias_rope_store(
                q,
                k,
                v,
                bq,
                bk,
                bv,
                kv_k,
                kv_v,
                nqt,
                nkt,
                hd,
                freq_base,
                freq_scale,
                *freqs,
                positions,
                cells,
                self.kv_layout,
            );
        }
    }

    /// 8g②: turn on deliberate prefill capture for tests (the pp16/pp300
    /// bit-parity harness is the validation gate).
    #[cfg(test)]
    pub(crate) fn set_prefill_capture_for_test(&mut self, enabled: bool) {
        self.prefill_capture = enabled;
    }

    #[cfg(test)]
    pub(crate) fn set_graphs_enabled_for_test(&mut self, enabled: bool) {
        self.graphs_mode = if enabled {
            GraphMode::Enabled
        } else {
            GraphMode::Disabled
        };
        self.graph_execs.clear();
        self.graph_runs.clear();
    }

    /// #1142: disable memo hits for a differential gate (the scratch stays
    /// per input; every request re-launches the conversion).
    #[cfg(test)]
    pub(crate) fn set_pos_memo_enabled_for_test(&mut self, enabled: bool) {
        self.pos_memo_enabled = enabled;
    }

    /// #1142: number of `f32_bits_to_i32` launches issued by `positions_i32`.
    #[cfg(test)]
    pub(crate) fn pos_conversion_count_for_test(&self) -> u64 {
        self.pos_conversions
    }

    /// Phase 7d (CUDA Graph capture/replay), llama.cpp's state machine:
    ///
    /// - executions 1 and 2 of a `(uid, range)` split run direct launches
    ///   (warmup — one-shot graphs like prefill never reach capture);
    /// - the 3rd execution opens a stream-capture window around the node loop
    ///   (this call returns `false`; the window is closed by `synchronize`,
    ///   which instantiates, launches once so the step still produces output,
    ///   and caches the exec);
    /// - subsequent executions launch the captured graph and return `true`
    ///   (the caller skips the node loop). Input staging buffers were
    ///   H2D-filled before the split at stable addresses, so replay reads
    ///   fresh data — the invariant llama.cpp relies on.
    ///
    /// A pool_gen change invalidates the stored exec (pointers may differ).
    /// `MINFER_NO_CUDA_GRAPH=1` or any failure disables graphs for the
    /// backend's lifetime and everything falls back to direct launches.
    fn graph_replay_step(
        &mut self,
        uid: u64,
        range: (usize, usize),
        nt_hint: Option<usize>,
    ) -> bool {
        let _bound = self.bind();
        if self.graphs_mode != GraphMode::Enabled {
            return false;
        }
        // a replay launch into OUR OWN open capture window would be
        // CUDA-invalid — defer to direct execution (Phase 8 review;
        // unreachable today: 7e③ made graphs single-split)
        if self.capturing.is_some() {
            return false;
        }
        let key = (uid, range);
        if let Some(pos) = self
            .graph_execs
            .iter()
            .position(|g| g.uid == uid && g.range == range)
        {
            let attn_regime_ok = attn_regime_captured_ok(
                self.graph_execs[pos].attn_regime,
                attn_regime_for_rows(self.positions_rows),
            );
            if self.graph_execs[pos].pool_gen != self.pool_gen
                || self.graph_execs[pos].kv_layout != self.kv_layout
                || !attn_regime_ok
            {
                // pool churned since capture (pointers may differ), the KV
                // layout moved (the recorded kernels were instantiated for the old
                // tag: `store_kv_f16` vs `store_kv_q8_0`, the layout-tagged
                // attention), or the positions bound crossed `H4W_MIN_NKV` and
                // the capture holds only the sibling that is now dead (#1200: the
                // D3-4 L1 dispatch self-gates on device `positions[0]`, so
                // replaying it would leave `partial` stale) — replaying any of
                // these would run the wrong kernel. Re-capture.
                let g = self.graph_execs.remove(pos);
                self.graph_runs.remove(&key);
                self.state.graph_destroy(g.exec);
            } else {
                let exec = self.graph_execs[pos].exec;
                // a plain stream launch — serialized like any other stream op
                let _sg = self.stream_guard();
                if self.state.graph_launch_exec(exec) {
                    return true;
                }
                eprintln!("CUDA: graph replay launch failed; graphs disabled for this session");
                self.graphs_mode = GraphMode::Disabled;
                return false;
            }
        }
        let runs = self.graph_runs.entry(key).or_insert(0);
        *runs += 1;
        // 8g①: capture decode-shaped graphs by default (nt_hint None = no
        // matmul in the graph, synthetic tests). Prefill-shaped graphs
        // (nt > 1) capture only with the prefill_capture gate: 8g② made
        // that a deliberate opt-in after an audit caught unvalidated
        // capture; R3-B (2026-08-31) flips the default ON — the 3-run
        // protocol bounds the cost, A1 made the real prefill graph a
        // single split, and the pp16/pp300 bit-parity harness validated
        // replay at real-prefill scale. MINFER_NO_PREFILL_CAPTURE=1 opts
        // out (8g① semantics).
        //
        // #218 — the warmup count is **load-bearing**, not just a cost bound.
        // The prefill-GEMM >48 KiB dynamic-smem attribute is set lazily on an
        // instantiation's first launch and cached per instantiation
        // (`gemm_smem_optin`); the design's stated invariant is that the
        // attribute is in force *before* a window opens and is never set
        // *inside* one (`docs/CUDA-BACKEND-DESIGN.md` §2.4). Three things hold
        // it up, and changing any of them is a design change:
        //   1. `capture_warmup` (default 3) means the first launch of an
        //      instantiation happens on an uncaptured run — the one
        //      `cudaFuncSetAttribute` lands there;
        //   2. `graph_begin_capture` opens in `cudaStreamCaptureModeThreadLocal`
        //      (#188's measured choice), so a foreign thread's driver call
        //      cannot belong to this window;
        //   3. the per-instantiation cache means the in-window launch re-reads
        //      the answer instead of asking the driver again.
        // `cuda_prefill_smem_optin_is_never_set_inside_a_capture_window` pins
        // (1)+(3) for a real >48 KiB captured prefill; `MINFER_TEST_CAPTURE_WARMUP=1`
        // is the test-only seam that drives the opt-in into the window and turns
        // that gate red.
        if *runs >= self.capture_warmup
            && self.capturing.is_none()
            && nt_hint.map_or(true, |nt| nt == 1 || self.prefill_capture)
        {
            // Issue #188: no stream lock. The capture window is opened on THIS
            // backend's own stream, and the mode is thread-local, so no other
            // backend's work can be recorded into this graph or invalidate it.
            if self.state.graph_begin_capture() {
                // #1142: a capture window must record the conversion kernel for
                // every input the split touches. A memo hit is not captured, so
                // clear any direct-warmup entry before opening the window; a
                // replayed graph then re-reads the input from its new contents.
                self.exec_gen = self.exec_gen.wrapping_add(1);
                self.pos_memo.clear();
                // #1200: the regime of the launches this window records becomes
                // part of the captured graph's identity (closed by
                // `close_capture_or_sync`); a forward whose positions bound
                // implies a different regime must re-capture, exactly like a
                // changed `kv_layout`.
                self.capture_attn_regime = 0;
                self.capturing = Some(key);
            } else {
                eprintln!("CUDA: stream capture unavailable; graphs disabled for this session");
                self.graphs_mode = GraphMode::Disabled;
            }
        }
        false
    }

    /// Issue #188: stream-work serialization is gone. Every backend holds its
    /// own stream, so there is no shared stream to exclude another backend from.
    /// Kept as a `None`-returning shim so the historical call sites read as the
    /// no-op they now are; a caller must not rely on mutual exclusion here.
    fn stream_guard(&self) -> Option<()> {
        None
    }

    /// Close an open capture window (instantiate + launch once + cache), or
    /// fall back to a plain synchronize. Called at split boundaries (`block =
    /// false` since #138 — see the trait's `retire`) and after the last split
    /// (`block = true`) — never inside a capture window.
    ///
    /// `block` is the only difference between the boundary close and the drain:
    /// the capture must be *ended and launched* either way (capture records
    /// launches without executing them, and the copies that follow it on the same
    /// stream are ordered behind the launch), while the `cudaStreamSynchronize`
    /// that makes the host wait for it is exactly what #138 defers to the
    /// consumer's first read. The failure arm keeps its sync in both modes: the
    /// step's outputs are undefined there, and a caller that has just lost a graph
    /// should see the error before it reads them.
    fn close_capture_or_sync(&mut self, block: bool) {
        if let Some(key) = self.capturing.take() {
            let _bound = self.bind();
            let exec = self.state.graph_end_capture_to_exec();
            let ok = !exec.is_null() && self.state.graph_launch_exec(exec);
            if ok {
                self.graph_execs.push(CapturedGraph {
                    exec,
                    uid: key.0,
                    range: key.1,
                    pool_gen: self.pool_gen,
                    kv_layout: self.kv_layout,
                    attn_regime: self.capture_attn_regime,
                    // The exec's kernels resolve weight pointers at capture time;
                    // from here until this graph is dropped a model drop must keep
                    // those buffers (ADR-0078).
                    lease: crate::cuda::CaptureLease::acquire(),
                });
                if block {
                    self.state_sync();
                }
            } else {
                self.state.graph_destroy(exec);
                // The recorded launches never executed — this step's
                // outputs are undefined. End-of-capture failure is
                // effectively unreachable for our graphs (no host syncs,
                // no readbacks, async D2D only inside the window), so log
                // loudly, disable, and surface the broken state to the
                // next caller via a poisoned error on the next replay.
                eprintln!(
                    "CUDA: graph capture end/instantiate/launch failed; \
                     graphs disabled for this session (this step's split did not execute — \
                     rerun with MINFER_NO_CUDA_GRAPH=1)"
                );
                self.graphs_mode = GraphMode::Disabled;
                self.state_sync();
                // NOTE: there is no poisoned-error mechanism — later steps
                // run direct-launch with graphs disabled; this step's outputs
                // were undefined and are consumed as-is. (Phase 8 review:
                // the old comment claimed otherwise.)
            }
            return;
        }
        if block {
            self.state_sync();
        }
    }

    /// D1: a reference's device pointer with its window applied. D1 views are
    /// `F32` (the allocator refuses anything else), so the element offset is
    /// scaled by 4 bytes.
    ///
    /// F5: also the F5 registry hooks' way to resolve a source pointer
    /// (`cuda_backend::copy_cross`) before they borrow the pool mutably.
    pub(crate) fn ptr_of_ref(&self, r: BufRef) -> Result<*mut std::ffi::c_void, String> {
        let base = self.ptr_of(r.id)?;
        if r.offset == 0 {
            return Ok(base);
        }
        Ok(unsafe { (base as *mut u8).add(r.offset * 4) as *mut std::ffi::c_void })
    }

    fn ptr_of(&self, id: usize) -> Result<*mut std::ffi::c_void, String> {
        match self.pool.get(id) {
            Some(b) if !b.ptr.is_null() => Ok(b.ptr),
            Some(_) => Err(format!("cuda: buffer {id} has a null device pointer")),
            None => Err(format!("cuda: unknown buffer id {id}")),
        }
    }

    /// Sync D2H readback of a pool buffer as owned data. This is the alloc.rs
    /// `copy_to_cpu` CUDA arm (the trait's `read_host` cannot return a borrowed
    /// slice for a staged transfer). Explicit `sync()` first: never rely on the
    /// legacy-default-stream's implicit synchronization with blocking streams.
    pub fn copy_to_host(&self, id: usize) -> Option<Vec<f32>> {
        let _bound = self.bind();
        let b = self.pool.get(id)?;
        if b.ptr.is_null() || b.bytes == 0 {
            return None;
        }
        let _sg = self.stream_guard();
        let mut out = vec![0f32; b.bytes / 4];
        self.blocking_readbacks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.state_sync();
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, b.bytes) };
        // R3-A2: read through the pinned staging buffer (pageable-memcpy
        // bounce removed); MINFER_NO_PINNED_READBACK=1 reverts.
        self.state.copy_from_device_pinned(b.ptr, dst);
        Some(out)
    }

    /// F5: the number of **blocking** device→host readbacks this backend has
    /// performed (`copy_to_host`, which syncs the stream and then copies). The
    /// hot path must issue none of these; the values that legitimately do are the
    /// enumerated host-visible ones (logits, KV session save, debug dumps,
    /// capture fallbacks) — see `docs/BACKEND-REGISTRY-DESIGN.md` §11.
    /// (The F5 gates are tests, so the production build has no caller.)
    /// Test-only (#238): driven by `graph::cuda_backend::tests::staging::a_split_graph_waits_once_per_staged_copy_and_stays_bitwise` and `models::qwen2::graph::tests::offload_copy::async_cross_copies_never_block_and_stay_bitwise_identical`; `#[cfg(test)]` keeps it out of production builds.
    #[cfg(test)]
    pub(crate) fn blocking_readback_count(&self) -> u64 {
        self.blocking_readbacks
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// #138: the high-water mark of cross-backend copies enqueued but not yet
    /// waited on (see [`Self::cross_inflight_peak`]). Test-only (#138): driven by
    /// `graph::cuda_backend::tests::staging::a_boundary_with_several_staged_inputs_defers_its_waits`;
    /// `#[cfg(test)]` keeps it out of production builds.
    #[cfg(test)]
    pub(crate) fn cross_inflight_peak(&self) -> usize {
        self.cross_inflight_peak
    }

    /// #138: restart the in-flight high-water mark from the number of slabs
    /// currently in use, so one backend can measure two copy disciplines in a row
    /// (the gate drives the F5 enqueue-then-wait order by hand after the
    /// scheduler's deferred run). Test-only (#138), same gate as
    /// [`Self::cross_inflight_peak`].
    #[cfg(test)]
    pub(crate) fn reset_cross_inflight_peak(&mut self) {
        self.cross_inflight_peak = self.cross_slabs.iter().filter(|s| s.in_use).count();
    }

    /// Issue #185: this backend's own count of full-stream host stalls
    /// (`CudaState::sync`, the only `cudaStreamSynchronize` in the device layer).
    ///
    /// The F5 gates read this held per instance: a delta around one workload is
    /// then attributable to that workload, whereas a process-wide total would
    /// move whenever *any* other thread syncs (the parallel harness ran the F5
    /// gate beside ~27 other device tests). The process-wide counter this
    /// replaced was deleted in [#242].
    /// Test-only (#238): driven by `graph::cuda_backend::tests::capture::stream_sync_counts_are_per_backend_not_process_wide`; `#[cfg(test)]` keeps it out of production builds.
    ///
    /// [#242]: https://github.com/yusiwen/minfer/issues/242
    #[cfg(test)]
    pub(crate) fn stream_sync_count(&self) -> u64 {
        self.stream_syncs.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Issue #185: `CudaState::sync` with this backend's stall counter bumped in
    /// the same call, so the count and the stall cannot drift apart. Every sync
    /// this backend performs goes through here.
    fn state_sync(&self) {
        let _bound = self.bind();
        self.stream_syncs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.state.sync();
    }

    /// F5: enqueue the **asynchronous** device→host staging copy of one node's
    /// output. Returns after queueing the transfer and recording its event; the
    /// bytes are not valid until [`Self::take_cross`] waits on that event.
    ///
    /// `src` is the source buffer's device pointer and `bytes` its length in
    /// bytes; `dst` is the destination backend's staging reference (the host
    /// buffer the consumer reads).
    fn enqueue_cross_host(
        &mut self,
        uid: u64,
        node: NodeId,
        dst: BufRef,
        src: *const std::ffi::c_void,
        bytes: usize,
    ) -> Result<(), String> {
        let _bound = self.bind();
        if bytes == 0 {
            return Err(format!(
                "cuda: node {node} has an empty staging copy (0 bytes)"
            ));
        }
        let _sg = self.stream_guard();
        let slab = self.take_cross_slab(bytes)?;
        let ptr = self.cross_slabs[slab].ptr;
        self.state.copy_to_host_async(src, ptr, bytes)?;
        // The event is recorded *after* the copy on the same stream, so waiting
        // on it is exactly "the transfer has landed" — never an earlier point.
        let event = self.state.record_event()?;
        self.cross_pending.push(CrossPending {
            uid,
            node,
            dst,
            slab,
            bytes,
            event,
        });
        Ok(())
    }

    /// F5: wait on a pending cross copy's event and hand its bytes back, then
    /// release the slab and the event. `None` when this backend has no pending
    /// copy for `(uid, node, dst)` — the pair took the allocator's synchronous
    /// path, so its phase B is a no-op.
    fn take_cross(
        &mut self,
        uid: u64,
        node: NodeId,
        dst: BackendTag,
    ) -> Result<Option<Vec<f32>>, String> {
        let _bound = self.bind();
        let Some(pos) = self
            .cross_pending
            .iter()
            .position(|p| p.uid == uid && p.node == node && p.dst.backend == dst)
        else {
            return Ok(None);
        };
        let rec = self.cross_pending.remove(pos);
        let _sg = self.stream_guard();
        let r = self.state.wait_event(rec.event);
        // Release the event and the slab whatever the wait said: a failed wait
        // must not leak the pinned memory, and the caller turns the `Err` into a
        // loud boundary failure.
        self.state.event_destroy(rec.event);
        self.cross_slabs[rec.slab].in_use = false;
        r?;
        let bytes = rec.bytes;
        let data = unsafe {
            std::slice::from_raw_parts(self.cross_slabs[rec.slab].ptr as *const f32, bytes / 4)
        };
        Ok(Some(data.to_vec()))
    }

    /// F5: an idle pinned slab of at least `bytes`, growing the pool when every
    /// slab is in use. The smallest sufficient slab is chosen so a 4 KB staging
    /// copy does not occupy the 4 MB slab a prefill left behind.
    fn take_cross_slab(&mut self, bytes: usize) -> Result<usize, String> {
        let _bound = self.bind();
        let mut best: Option<usize> = None;
        for (i, s) in self.cross_slabs.iter().enumerate() {
            if s.in_use || s.bytes < bytes {
                continue;
            }
            if best.is_none_or(|b| s.bytes < self.cross_slabs[b].bytes) {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            self.cross_slabs[i].in_use = true;
            self.note_cross_inflight();
            return Ok(i);
        }
        // 64 KiB floor: a decode-step boundary copies KB-scale activations, and
        // rounding up avoids a realloc per layer.
        let need = bytes.max(64 << 10);
        let ptr = self.state.host_alloc(need).ok_or_else(|| {
            format!("cuda: pinned staging allocation of {need} bytes failed (cudaHostAlloc)")
        })?;
        self.cross_slabs.push(CrossSlab {
            ptr: ptr as *mut std::ffi::c_void,
            bytes: need,
            in_use: true,
        });
        self.note_cross_inflight();
        Ok(self.cross_slabs.len() - 1)
    }

    /// #138: record how many cross slabs are in use right now (see
    /// [`Self::cross_inflight_peak`]). Called on every slab acquisition, which is
    /// the only point the count can rise.
    fn note_cross_inflight(&mut self) {
        let n = self.cross_slabs.iter().filter(|s| s.in_use).count();
        self.cross_inflight_peak = self.cross_inflight_peak.max(n);
    }

    /// Viz/trace capture: queue an async D2H of pool buffer `id` into the
    /// pinned capture staging (see `CaptureStaging`). `false` = refused
    /// (unknown/empty buffer, or it does not fit under the staging ceiling) —
    /// the caller falls back to the per-node sync `copy_to_host`.
    pub fn capture_enq(&mut self, id: usize) -> bool {
        let _bound = self.bind();
        let Some(b) = self.pool.get(id) else {
            return false;
        };
        if b.ptr.is_null() || b.bytes == 0 {
            return false;
        }
        let _sg = self.stream_guard();
        self.cap.queue(self.state.stream(), b.ptr, b.bytes)
    }

    /// One stream sync, then drain the capture staging: one `Vec<f32>` per
    /// successfully enqueued buffer, in enqueue order.
    pub fn capture_drain(&mut self) -> Vec<Vec<f32>> {
        // Issue #188: bind first — `CaptureStaging::drain` syncs a stream, and it
        // must be the stream the queued D2H copies were issued on.
        let _bound = self.bind();
        self.cap.drain(self.state)
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        // Issue #188: bind this backend's stream so the teardown's host-side
        // transfers (and any queued work still in flight) are scoped to it.
        // `cudaFree`/`cudaFreeHost` are context-wide; with the stream
        // non-blocking they no longer implicitly sync against another engine's
        // capturing stream, and the capture mode is thread-local.
        let _bound = self.bind();
        // Pools live as long as the backend (inside GraphCache); only real
        // teardown frees device memory. free_buffer() only recycles.
        for b in &self.pool {
            Self::state_free(b.ptr);
        }
        self.pool.clear();
        self.free.clear();
        for (_, (ptr, _)) in self.pos_scratch.drain() {
            Self::state_free(ptr);
        }
        // F5: release the async staging pool (a pending copy's event is destroyed
        // first — `cudaFreeHost` syncs, so the bytes are gone either way).
        for p in self.cross_pending.drain(..) {
            self.state.event_destroy(p.event);
        }
        for s in self.cross_slabs.drain(..) {
            self.state.host_free(s.ptr as *mut u8);
        }
        for g in &self.graph_execs {
            self.state.graph_destroy(g.exec);
        }
        self.graph_execs.clear();
        self.capturing = None;
        // Last, so every operation above ran on a live stream.
        self.state.destroy_stream(self.stream);
        self.stream = std::ptr::null_mut();
    }
}

impl CudaBackend {
    /// End an open capture window WITHOUT launching it (error path, Phase 8
    /// review): the recorded launches never executed, so the split's outputs
    /// are invalid. Disables graph capture for the session.
    fn abort_capture(&mut self, cause: &str) {
        if let Some(key) = self.capturing.take() {
            let _bound = self.bind();
            let exec = self.state.graph_end_capture_to_exec();
            if !exec.is_null() {
                self.state.graph_destroy(exec);
            }
            self.graphs_mode = GraphMode::Disabled;
            eprintln!(
                "CUDA: node error inside capture window (split {key:?}); capture aborted, \
                 graphs disabled for this session: {cause}"
            );
            self.state_sync();
        }
    }

    fn execute_node_inner(
        &mut self,
        node: &CNode,
        in_bufs: &[BufRef],
        out_buf: BufRef,
        kv_pair: Option<(usize, usize)>,
    ) -> Result<(), String> {
        // one lock acquisition per node; None while this backend itself is
        // capturing (its own enqueues are the recorded work)
        let _sg = self.stream_guard();
        // r49: the MMQ A-quantize memoization is valid only across CONSECUTIVE
        // MatMul nodes sharing the same src A. ANY other node kind clears it
        // (conservative — no write tracking): a matmul src buffer is immutable
        // within its own run, but the allocator's buffer-id reuse could
        // otherwise alias a late matmul's A onto a cached one. Transposed-b
        // matmuls also route here (they error below) but never consult MMQ.
        // D3-5 1a: Op::FusedFFN joins the preserve set — its input is the
        // ffn_norm rms output whose pad40 plane the fused rms epilogue just
        // recorded, and the internal gu matmul is that src's first consumer
        // (same consecutive-consumer window as MatMul→MatMul; any node
        // between the producer and here would have cleared the entry).
        // #1109: the mixed-quant `FusedQkvNorm` arm joins it for the same reason:
        // its internal three matmuls are the unfused chain's three MatMul nodes,
        // so the first one must hit the pad40 plane the preceding rms_norm just
        // recorded (otherwise the fused node would pay a standalone quantize the
        // unfused chain did not).
        // #1135: the concat arm's internal matmul is the unfused chain's single
        // MatMul node, so its f32/f16 KV path preserves the same plane. The
        // packed q8_0 KV concat arm keeps the pre-#1135 clear (its launch stream
        // is otherwise unchanged), and Metal has its own backend.
        // #1190: `Op::FusedQKV` — Qwen2's homogeneous concat decode spine — joins
        // the set for the same reason the `FusedQkvNorm` arms did: its internal
        // concat matmul is the unfused chain's single QKV MatMul node and must
        // hit the plane the preceding pre-norm recorded at `in_bufs[0]`. Its
        // epilogue (`attn_bias_rope_store` / `attn_bias_rope_store_q8_0`) reads
        // the q|k|v concat output and the positions/cells inputs, never the
        // activation plane, so the preserve holds for f32/f16 and packed q8_0 KV
        // alike; the next Attn/KvcacheLoad node still clears the cache.
        let qkv_norm_keeps_mmq_cache = match (&node.op, &node.meta) {
            (Op::FusedQkvNorm { .. }, NodeMeta::FusedQkvNorm(m)) => match &m.weights {
                FusedQkvNormWeights::Mixed { .. } => true,
                FusedQkvNormWeights::Concat { .. } => self.kv_layout != crate::cuda::KV_LAYOUT_Q8_0,
            },
            _ => false,
        };
        // #1189: `Op::View` is a no-op alias (D1): it writes nothing, so a
        // recorded plane stays valid across it. The memo is keyed by the source
        // pointer, so a zero-offset view keeps that pointer and its y consumers
        // hit the plane a fused decode producer recorded, while a non-zero
        // offset (the residual window) changes the pointer and a window
        // consumer misses and quantizes from its own address. This is what lets
        // the in-place residual-add rewrite place its window view in the
        // producer -> matmul window without paying a standalone quantize.
        let fused_qkv_keeps_mmq_cache = matches!(&node.op, Op::FusedQKV { .. });
        let view_preserves_mmq_cache = matches!(&node.op, Op::View { .. });
        if !matches!(&node.op, Op::MatMul { .. } | Op::FusedFFN)
            && !qkv_norm_keeps_mmq_cache
            && !fused_qkv_keeps_mmq_cache
            && !view_preserves_mmq_cache
        {
            self.state.clear_mmq_cache();
        }
        match &node.op {
            // Inputs are host-filled by the allocator; KvcacheLoad is a view
            // of the persistent K region (out_buf IS the region — no kernel).
            Op::Input | Op::KvcacheLoad { .. } => Ok(()),
            // D1: view-like nodes own nothing — the allocator mapped the node
            // onto its parent's buffer, so there is no copy to perform (and a
            // d2d copy from a buffer to itself would be wasted traffic at best).
            Op::View { .. } | Op::Reshape { .. } | Op::Permute { .. } => {
                let src = *in_bufs
                    .first()
                    .ok_or_else(|| format!("cuda: {} without source buffer", node.name))?;
                if src.id != out_buf.id {
                    return Err(format!(
                        "cuda: {} is a view but its output buffer is not its source's (D1 aliasing                          missing); refusing to copy silently",
                        node.name
                    ));
                }
                Ok(())
            }
            // 7e③: row gather. Embed meta = weight gather + dequantize (the
            // embedding, type dispatched on device); no meta = generic f32
            // gather (the G3 tail reduction). ids are I32-as-f32 bits.
            Op::GetRows => match &node.meta {
                NodeMeta::Embed(m) => {
                    let wptr = self.state.get_weight_ptr(&m.weight_name).ok_or_else(|| {
                        format!(
                            "cuda: {} weight '{}' not registered",
                            node.name, m.weight_name
                        )
                    })?;
                    let n_embd = node.out_shape[0];
                    let nt = node.out_shape[1];
                    self.state.embed_rows_on_gpu(
                        m.weight_ttype,
                        wptr,
                        self.ptr_of_ref(in_bufs[0])?,
                        self.ptr_of_ref(out_buf)?,
                        n_embd,
                        nt,
                        self.state.is_weight_padded(&m.weight_name),
                    )?;
                    Ok(())
                }
                NodeMeta::None => {
                    let n_embd = node.out_shape[0];
                    let nt = node.out_shape[1];
                    self.state.gather_rows_f32_on_gpu(
                        self.ptr_of_ref(in_bufs[0])?,
                        self.ptr_of_ref(in_bufs[1])?,
                        self.ptr_of_ref(out_buf)?,
                        n_embd,
                        nt,
                    );
                    Ok(())
                }
                other => Err(format!("get_rows node with unexpected meta: {other:?}")),
            },

            Op::Add => {
                let n = out_buf.len;
                if in_bufs[0].len != n || in_bufs[1].len != n {
                    return Err(format!("cuda: {}: add input size mismatch", node.name));
                }
                self.state.add_f32(
                    self.ptr_of_ref(in_bufs[0])?,
                    self.ptr_of_ref(in_bufs[1])?,
                    self.ptr_of_ref(out_buf)?,
                    n,
                );
                Ok(())
            }
            Op::Mul => {
                let n = out_buf.len;
                if in_bufs[0].len != n || in_bufs[1].len != n {
                    return Err(format!("cuda: {}: mul input size mismatch", node.name));
                }
                self.state.mul_f32(
                    self.ptr_of_ref(in_bufs[0])?,
                    self.ptr_of_ref(in_bufs[1])?,
                    self.ptr_of_ref(out_buf)?,
                    n,
                );
                Ok(())
            }
            // In-place op (alias rule, graph rules §5): stage via D2D copy when
            // the allocator did not alias the input, then run on the output.
            Op::Silu => {
                if in_bufs[0].id != out_buf.id {
                    self.copy_d2d(in_bufs[0], out_buf)?;
                }
                self.state.silu_f32(self.ptr_of_ref(out_buf)?, out_buf.len);
                Ok(())
            }
            Op::SwiGLU => {
                let n = out_buf.len;
                if in_bufs[0].len != n || in_bufs[1].len != n {
                    return Err(format!("cuda: {}: swiglu input size mismatch", node.name));
                }
                // r51/r52: producer-fused A-quantize (MINFER_MMQ_A_FUSE + full
                // MMQ gate set; r60: default-on, "0" opts out): in the prefill
                // graph the swiglu output is
                // EXCLUSIVELY the down projection's GEMM input, so compute
                // the pad40_t plane in the same pass and register it in the
                // MmqCache — prefill_mmq consumes it with no re-quantize.
                // Rows >= 16 keeps decode (nt==1, capture window, FusedFFN)
                // and short-prefill (nt < 16 never reaches prefill_mmq) on
                // the unfused pair; dim % 32 admits the legacy raw-NB tail
                // shapes since #1074 (the fused producer writes nchunk_pad).
                // r52 mode 2 additionally SKIPS the f32 output write: the
                // output's sole consumers are the immediately following
                // consecutive MatMul nodes reading the plane via the MmqCache
                // (window-safety proof: docs/CUDA_OPTIMIZATION.md P6 r52; the
                // dead_write cache guard turns any window violation into a
                // loud error instead of reading the unwritten buffer). Plane
                // OOM degrades to mode 1, then to the unfused pair.
                let dim = node.out_shape[0];
                let rows = if dim > 0 { n / dim } else { 0 };
                // #878 step 4: the fused producer may run only when every consumer
                // reads the transposed plane — a q8_0 GEMM reads the native pad40
                // plane and would lose its coalesced staging (record 127).
                let fuse_ok = self.fused_a_ok(node.id);
                // #1002: an all-q8_0 consumer group instead reads the panel's
                // pre-swizzled plane; the fused producer writes it (plus the f32
                // output, mode 1), so the panel GEMM's prepass is a cache hit.
                let q80_fuse_ok =
                    self.fused_a_q80_ok(node.id) && self.state.mmq_q80_swz_fusion_enabled();
                // #1006: only the strict direct/contiguous panel-ready window
                // may skip the f32 output write; mode 2 and the reader/legacy
                // gates are in `mmq_q80_swz_skip_f32_enabled`.
                let q80_skip_ok = q80_fuse_ok
                    && self.fused_a_q80_panel_ok(node.id)
                    && self.state.mmq_q80_swz_skip_f32_enabled();
                if dim > 0 && n == dim * rows && rows >= 16 && dim % 256 == 0 && q80_fuse_ok {
                    if q80_skip_ok
                        && self
                            .state
                            .swiglu_quant_swz_nw(
                                self.ptr_of_ref(in_bufs[0])?,
                                self.ptr_of_ref(in_bufs[1])?,
                                self.ptr_of_ref(out_buf)?,
                                dim,
                                rows,
                            )
                            .is_ok()
                    {
                        return Ok(());
                    }
                    if self
                        .state
                        .swiglu_quant_swz(
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of_ref(in_bufs[1])?,
                            self.ptr_of_ref(out_buf)?,
                            dim,
                            rows,
                        )
                        .is_ok()
                    {
                        return Ok(());
                    }
                } else if dim > 0 && n == dim * rows && rows >= 16 && dim % 32 == 0 && fuse_ok {
                    // #1013: mode 2 skips only inside the strict window; outside
                    // it the node falls back to mode 1, which writes the f32.
                    match self.kquant_producer_mode(node.id) {
                        2 => {
                            if self
                                .state
                                .swiglu_quant_nw(
                                    self.ptr_of_ref(in_bufs[0])?,
                                    self.ptr_of_ref(in_bufs[1])?,
                                    self.ptr_of_ref(out_buf)?,
                                    dim,
                                    rows,
                                )
                                .is_ok()
                            {
                                return Ok(());
                            }
                            if self
                                .state
                                .swiglu_quant(
                                    self.ptr_of_ref(in_bufs[0])?,
                                    self.ptr_of_ref(in_bufs[1])?,
                                    self.ptr_of_ref(out_buf)?,
                                    dim,
                                    rows,
                                )
                                .is_ok()
                            {
                                return Ok(());
                            }
                        }
                        1 => {
                            if self
                                .state
                                .swiglu_quant(
                                    self.ptr_of_ref(in_bufs[0])?,
                                    self.ptr_of_ref(in_bufs[1])?,
                                    self.ptr_of_ref(out_buf)?,
                                    dim,
                                    rows,
                                )
                                .is_ok()
                            {
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                }
                // #1194: decode (rows == 1) two-input SwiGLU producer fuses the
                // pad40 q8_0 epilogue — the unfused-FFN down projection's
                // decode matmul group hits the MmqCache plane recorded against
                // `dst` instead of launching a standalone quantize_q8_0_pad40.
                // The f32 output is bit-identical to the shipped swiglu_f32
                // and the q8 bytes to the standalone quantize; the node's own
                // cache clear above ran before this record (Op::SwiGLU is not
                // in the preserve set), and the following MatMul is, so the
                // plane survives exactly to its decode_quantize_native consult.
                // MINFER_NO_DECODE_A_FUSE=1 falls through to swiglu_f32 with no
                // plane recorded (the unfused pair, A/B gate).
                if rows == 1
                    && dim > 0
                    && dim % 32 == 0
                    && !crate::cuda::CudaState::no_decode_a_fuse()
                {
                    self.state.swiglu_f32_quant_on_gpu(
                        self.ptr_of_ref(in_bufs[0])?,
                        self.ptr_of_ref(in_bufs[1])?,
                        self.ptr_of_ref(out_buf)?,
                        dim,
                    );
                    return Ok(());
                }
                self.state.swiglu_f32(
                    self.ptr_of_ref(in_bufs[0])?,
                    self.ptr_of_ref(in_bufs[1])?,
                    self.ptr_of_ref(out_buf)?,
                    n,
                );
                Ok(())
            }

            Op::RmsNorm { eps } => {
                // #1189: the two-input form is the decode fused residual add +
                // RMSNorm (the `graph::add_rms` fusion rule): out = [2*d, 1, 1, 1]
                // with y (the normed rows) at offset 0 and h = a + b at offset
                // d. One kernel writes h, y and (unless MINFER_NO_DECODE_A_FUSE
                // disables it) the pad40 q8_0 plane, recorded against y so the
                // following decode matmul group hits it. Single-input RmsNorm
                // keeps the paths below unchanged.
                if in_bufs.len() == 2 {
                    let nt = node.out_shape[1];
                    let out_shape = node.out_shape;
                    if nt != 1 || out_shape[0] % 2 != 0 || out_shape[2] != 1 || out_shape[3] != 1 {
                        return Err(format!(
                            "cuda: {}: two-input rms_norm is decode-only [2*d,1,1,1], got {out_shape:?}",
                            node.name
                        ));
                    }
                    let d = out_shape[0] / 2;
                    if d == 0
                        || d % 32 != 0
                        || in_bufs[0].len < d
                        || in_bufs[1].len < d
                        || out_buf.len < 2 * d
                    {
                        return Err(format!(
                            "cuda: {}: add_rms_norm needs a/b of >= {d} and out of >= {} f32 (d % 32 == 0), got in [{}, {}] out {}",
                            node.name,
                            2 * d,
                            in_bufs[0].len,
                            in_bufs[1].len,
                            out_buf.len
                        ));
                    }
                    let wptr = self.norm_weight(node, d)?;
                    let base = self.ptr_of_ref(out_buf)? as *mut f32;
                    // y at offset 0; h at offset d (n == 1, so row 0).
                    let y_ptr = base;
                    let h_ptr = unsafe { base.add(d) };
                    let quant = !crate::cuda::CudaState::no_decode_a_fuse();
                    self.state.add_rms_norm_quant_on_gpu(
                        self.ptr_of_ref(in_bufs[0])?,
                        self.ptr_of_ref(in_bufs[1])?,
                        wptr,
                        h_ptr as *mut std::ffi::c_void,
                        y_ptr as *mut std::ffi::c_void,
                        d,
                        1,
                        *eps,
                        quant,
                    );
                    return Ok(());
                }
                let d = node.out_shape[0];
                // #169: the weight must be f32 of exactly `d` elements.
                let wptr = self.norm_weight(node, d)?;
                if d % 4 != 0 || d == 0 || out_buf.len % d != 0 {
                    return Err(format!(
                        "cuda: {}: rms_norm dim {d} must be a nonzero multiple of 4 (float4 kernel)",
                        node.name
                    ));
                }
                let n = out_buf.len / d;
                // r51/r52: producer-fused A-quantize — see the Op::SwiGLU arm.
                // Every rms_norm output in the prefill graph is exclusively
                // a GEMM input (q/k/v, gate/up; the output-norm/lm_head and
                // last-layer FFN run on the G3-tail n_out=1 rows, below the
                // n >= 16 gate). r52 mode 2 additionally skips the f32 output
                // write — same window-safety contract as the swiglu arm.
                // #878 step 4: same consumer gate as the SwiGLU arm — a q8_0 GEMM
                // must keep the f32 write and the native quantize.
                let fuse_ok = self.fused_a_ok(node.id);
                let q80_fuse_ok =
                    self.fused_a_q80_ok(node.id) && self.state.mmq_q80_swz_fusion_enabled();
                let q80_skip_ok = q80_fuse_ok
                    && self.fused_a_q80_panel_ok(node.id)
                    && self.state.mmq_q80_swz_skip_f32_enabled();
                if n >= 16 && d % 256 == 0 && q80_fuse_ok {
                    if q80_skip_ok
                        && self
                            .state
                            .rms_norm_quant_swz_nw(
                                self.ptr_of_ref(in_bufs[0])?,
                                wptr,
                                self.ptr_of_ref(out_buf)?,
                                d,
                                n,
                                *eps,
                            )
                            .is_ok()
                    {
                        return Ok(());
                    }
                    if self
                        .state
                        .rms_norm_quant_swz(
                            self.ptr_of_ref(in_bufs[0])?,
                            wptr,
                            self.ptr_of_ref(out_buf)?,
                            d,
                            n,
                            *eps,
                        )
                        .is_ok()
                    {
                        return Ok(());
                    }
                } else if n >= 16 && d % 32 == 0 && fuse_ok {
                    // #1013: same per-node effective mode as the SwiGLU arm.
                    match self.kquant_producer_mode(node.id) {
                        2 => {
                            if self
                                .state
                                .rms_norm_quant_nw(
                                    self.ptr_of_ref(in_bufs[0])?,
                                    wptr,
                                    self.ptr_of_ref(out_buf)?,
                                    d,
                                    n,
                                    *eps,
                                )
                                .is_ok()
                            {
                                return Ok(());
                            }
                            if self
                                .state
                                .rms_norm_quant(
                                    self.ptr_of_ref(in_bufs[0])?,
                                    wptr,
                                    self.ptr_of_ref(out_buf)?,
                                    d,
                                    n,
                                    *eps,
                                )
                                .is_ok()
                            {
                                return Ok(());
                            }
                        }
                        1 => {
                            if self
                                .state
                                .rms_norm_quant(
                                    self.ptr_of_ref(in_bufs[0])?,
                                    wptr,
                                    self.ptr_of_ref(out_buf)?,
                                    d,
                                    n,
                                    *eps,
                                )
                                .is_ok()
                            {
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                }
                // D3-5 1a: decode (n==1) producers fuse the pad40 q8
                // epilogue — bit-identical f32 y and q8 bytes, one launch
                // fewer per producer, and the following decode matmul group
                // skips its standalone quantize.
                if n == 1 && d % 32 == 0 && !crate::cuda::CudaState::no_decode_a_fuse() {
                    self.state.rms_norm_quant_on_gpu(
                        self.ptr_of_ref(in_bufs[0])?,
                        wptr,
                        self.ptr_of_ref(out_buf)?,
                        d,
                        n,
                        *eps,
                    );
                    return Ok(());
                }
                self.state.rms_norm(
                    self.ptr_of_ref(in_bufs[0])?,
                    Some(wptr),
                    self.ptr_of_ref(out_buf)?,
                    d,
                    n,
                    *eps,
                );
                Ok(())
            }
            // Per-head RMSNorm: the flat [nt*nh*hd] buffer is a contiguous
            // [nt*nh, hd] row matrix (t*(nh*hd) + h*hd == (t*nh+h)*hd), so the
            // same rms_norm kernel runs with d = hd (weight shared per head).
            Op::QkNorm { hd, eps, .. } => {
                let d = *hd;
                // #169: the per-head norm weight must be f32 of exactly `hd` elements.
                let wptr = self.norm_weight(node, d)?;
                if d % 4 != 0 || d == 0 || out_buf.len % d != 0 {
                    return Err(format!(
                        "cuda: {}: qk_norm head dim {d} must be a nonzero multiple of 4 (float4 kernel)",
                        node.name
                    ));
                }
                let n = out_buf.len / d;
                self.state.rms_norm(
                    self.ptr_of_ref(in_bufs[0])?,
                    Some(wptr),
                    self.ptr_of_ref(out_buf)?,
                    d,
                    n,
                    *eps,
                );
                Ok(())
            }

            // 7e⑤: decode FFN gate+up fusion (decode nt==1 only): one concat
            // matmul (ffn_gate|ffn_up rows → gate|up in the output buffer),
            // then an in-place offset swiglu folding silu(gate)*up into the
            // gate rows. The following down matmul reads rows 0..nf.
            Op::FusedFFN => {
                let meta = match &node.meta {
                    NodeMeta::FusedFfn(m) => m,
                    other => {
                        return Err(format!("fused_ffn node missing FusedFfnMeta: {other:?}"));
                    }
                };
                let wptr = self.state.get_weight_ptr(&meta.gu_weight).ok_or_else(|| {
                    format!(
                        "cuda: gu weight '{}' not registered ({})",
                        meta.gu_weight, node.name
                    )
                })?;
                let nt = node.out_shape[1];
                if nt != 1 {
                    return Err(format!(
                        "cuda: {}: FusedFFN is decode (nt==1) only, got nt={nt}",
                        node.name
                    ));
                }
                let od_total = 2 * meta.nf;
                // 1) concat matmul: x × [ffn_gate|ffn_up]
                self.state.matmul_f32_ptr_layout(
                    wptr,
                    meta.weight_ttype,
                    self.ptr_of_ref(in_bufs[0])?,
                    self.ptr_of_ref(out_buf)?,
                    od_total,
                    meta.in_dim,
                    nt,
                    self.state.is_weight_padded(&meta.gu_weight),
                )?;
                // 2) in-place swiglu: silu(rows 0..nf) × (rows nf..2*nf)
                let n = nt * meta.nf;
                let buf = self.ptr_of_ref(out_buf)?;
                // D3-5 1a: fuse the pad40 q8 epilogue for the following down
                // matmul (same fused-producer form as the rms arm).
                if n % 32 == 0 && !crate::cuda::CudaState::no_decode_a_fuse() {
                    self.state.swiglu_quant_off_on_gpu(buf, n, n);
                } else {
                    self.state.swiglu_f32_off_on_gpu(buf, n, n);
                }
                Ok(())
            }
            // D3-8: decode QKV fusion (G4 CUDA port of the Metal path): one
            // concat matmul (blk.{i}.attn_qkv = wq|wk|wv rows) + one fused
            // bias+rope+store pass, replacing the 7-launch unfused chain
            // (3 matmuls + add_bias×3 + rope×2 + store×2).
            // Bitwise argument: (1) the concat matmul — the decode MMVQ
            // kernels map one 256-thread block per row (row = blockIdx.x) and
            // the dispatch depends on (ttype, id, nt) only, so per-row results
            // cannot depend on od (probe: cuda_fused_qkv_concat_matmul_bitwise);
            // (2) the epilogue — math verbatim add_bias_f32 + rope_f32 +
            // store_kv_f32/f16 (probe: cuda_fused_qkv_epilogue_bitwise).
            // D3-8: mixed-quant QKV epilogue (class 2): q/k/v come from
            // three SEPARATE matmuls (mixed quant types — e.g. Q6_K attn_v —
            // cannot share the concat matmul); the SAME pointer-form kernel as
            // FusedQKV's epilogue applies the three biases, ropes q/k in
            // place, and stores k/v. The allocator aliases the output to q's
            // input buffer (the builder wires attention to this node, so q's
            // matmul buffer has exactly one consumer); fall back to a D2D copy
            // if it ever doesn't (RoPE arm pattern). Replaces the 7-launch
            // small-kernel tail (add_bias×3 + rope×2 + store×2) → 1 launch.
            Op::QkvBiasRopeStore { layer } => {
                let meta = match &node.meta {
                    NodeMeta::QkvBiasRopeStore(m) => m,
                    other => {
                        return Err(format!(
                            "qkv_bias_rope_store node missing QkvBiasRopeStoreMeta: {other:?}"
                        ));
                    }
                };
                let nt = node.out_shape[1];
                if nt != 1 {
                    return Err(format!(
                        "cuda: {}: QkvBiasRopeStore is decode (nt==1) only, got nt={nt}",
                        node.name
                    ));
                }
                if !matches!(meta.rope_style, RopeStyle::NonInterleaved) {
                    return Err(format!(
                        "cuda: {}: qkv epilogue rope style {:#?} not supported (this fused epilogue is neox-only; the standalone rope handles both, #735)",
                        node.name, meta.rope_style
                    ));
                }
                if meta.hd == 0 || meta.hd % 2 != 0 {
                    return Err(format!(
                        "cuda: {}: qkv epilogue head dim {} must be even",
                        node.name, meta.hd
                    ));
                }
                let (k_id, v_id) =
                    kv_pair.ok_or_else(|| format!("KV regions for layer {layer} not allocated"))?;
                // q: in-place (out aliases the q input; copy when it doesn't)
                if in_bufs[0].id != out_buf.id {
                    self.copy_d2d(in_bufs[0], out_buf)?;
                }
                let bias_ptr = |name: &Option<String>| -> Result<*mut std::ffi::c_void, String> {
                    match name {
                        Some(n) => self.state.get_weight_ptr(n).ok_or_else(|| {
                            format!("cuda: qkv epilogue bias '{n}' not registered on CUDA")
                        }),
                        None => Err("cuda: qkv epilogue bias missing".into()),
                    }
                };
                let bq = bias_ptr(&meta.bias_q)?;
                let bk = bias_ptr(&meta.bias_k)?;
                let bv = bias_ptr(&meta.bias_v)?;
                let pos = self.positions_i32(in_bufs[3].id)?;
                let cells = self.positions_i32(in_bufs[4].id)?;
                self.fused_qkv_epilogue(
                    self.ptr_of_ref(out_buf)?,
                    self.ptr_of_ref(in_bufs[1])?,
                    self.ptr_of_ref(in_bufs[2])?,
                    bq,
                    bk,
                    bv,
                    self.ptr_of(k_id)?,
                    self.ptr_of(v_id)?,
                    meta.nqt,
                    meta.nkt,
                    meta.hd,
                    meta.freq_base,
                    meta.freq_scale,
                    &freqs_arg(meta.freqs.as_deref()),
                    pos,
                    cells,
                );
                Ok(())
            }
            Op::FusedQKV { layer } => {
                let meta = match &node.meta {
                    NodeMeta::FusedQkv(m) => m,
                    other => {
                        return Err(format!("fused_qkv node missing FusedQkvMeta: {other:?}"));
                    }
                };
                let nt = node.out_shape[1];
                if nt != 1 {
                    return Err(format!(
                        "cuda: {}: FusedQKV is decode (nt==1) only, got nt={nt}",
                        node.name
                    ));
                }
                if !matches!(meta.rope_style, RopeStyle::NonInterleaved) {
                    return Err(format!(
                        "cuda: {}: fused qkv rope style {:#?} not supported (this fused epilogue is neox-only; the standalone rope handles both, #735)",
                        node.name, meta.rope_style
                    ));
                }
                if meta.hd == 0 || meta.hd % 2 != 0 {
                    return Err(format!(
                        "cuda: {}: fused qkv head dim {} must be even",
                        node.name, meta.hd
                    ));
                }
                let wptr = self.state.get_weight_ptr(&meta.qkv_weight).ok_or_else(|| {
                    format!(
                        "cuda: qkv weight '{}' not registered on CUDA ({})",
                        meta.qkv_weight, node.name
                    )
                })?;
                let od_total = meta.nqt + 2 * meta.nkt;
                // 1) concat matmul: x × [wq|wk|wv] → q|k|v concat buffer
                self.state.matmul_f32_ptr_layout(
                    wptr,
                    meta.weight_ttype,
                    self.ptr_of_ref(in_bufs[0])?,
                    self.ptr_of_ref(out_buf)?,
                    od_total,
                    meta.in_dim,
                    nt,
                    self.state.is_weight_padded(&meta.qkv_weight),
                )?;
                // 2) fused bias + rope + KV store in one kernel pass
                let (k_id, v_id) =
                    kv_pair.ok_or_else(|| format!("KV regions for layer {layer} not allocated"))?;
                let bias_ptr = |name: &Option<String>| -> Result<*mut std::ffi::c_void, String> {
                    match name {
                        Some(n) => self.state.get_weight_ptr(n).ok_or_else(|| {
                            format!("cuda: fused qkv bias '{n}' not registered on CUDA")
                        }),
                        None => Err("cuda: fused qkv bias missing".into()),
                    }
                };
                let bq = bias_ptr(&meta.bias_q)?;
                let bk = bias_ptr(&meta.bias_k)?;
                let bv = bias_ptr(&meta.bias_v)?;
                let pos = self.positions_i32(in_bufs[1].id)?;
                let cells = self.positions_i32(in_bufs[2].id)?;
                // pointer-form section bases into the concat output
                // [q|k|v]: q at 0, k at nqt, v at nqt+nkt (in-bounds by
                // construction: out = od_total = nqt + 2*nkt f32)
                let q_ptr = self.ptr_of_ref(out_buf)? as *mut f32;
                let (k_ptr, v_ptr) = unsafe {
                    (
                        q_ptr.add(meta.nqt) as *mut std::ffi::c_void,
                        q_ptr.add(meta.nqt + meta.nkt) as *mut std::ffi::c_void,
                    )
                };
                self.fused_qkv_epilogue(
                    q_ptr as *mut std::ffi::c_void,
                    k_ptr,
                    v_ptr,
                    bq,
                    bk,
                    bv,
                    self.ptr_of(k_id)?,
                    self.ptr_of(v_id)?,
                    meta.nqt,
                    meta.nkt,
                    meta.hd,
                    meta.freq_base,
                    meta.freq_scale,
                    &freqs_arg(meta.freqs.as_deref()),
                    pos,
                    cells,
                );
                Ok(())
            }
            // #200 / #1109: Qwen3's fused decode QKV spine. Two weight classes:
            // - homogeneous (`Concat`): one concat matmul (blk.{i}.attn_qkv),
            //   then (#1135) the same `attn_norm_rope_store` epilogue for f32/f16
            //   KV — per-head Q/K RMSNorm + no-bias rope + K/V store in one
            //   launch, replacing two `rms_norm_f32` + `attn_rope_store`. The
            //   packed q8_0 KV cache keeps its own arm: two in-place `rms_norm`
            //   launches at the q/k section bases (the unfused `Op::QkNorm`'s
            //   body), then `attn_rope_store_q8_0`;
            // - mixed quant (`Mixed`, #1109): three separate matmuls (mixed types
            //   cannot share a concat matmul) into the q|k|v sections of the same
            //   output buffer, then ONE `attn_norm_rope_store` launch that folds
            //   both per-head norms, the no-bias rope and the K/V store. The
            //   arithmetic is the unfused chain's verbatim (shared rms helpers +
            //   `minfer_rope_pair` + the store conversions), and each decode
            //   MMVQ row depends only on (ttype, id, nt), so the three matmuls
            //   are bitwise the unfused chain's three MatMul nodes.
            //   Both classes: 9 launches → 4 per layer (mixed) or 5 → 2
            //   (concat f32/f16; 4 → 2 on f32-kernel tiers).
            Op::FusedQkvNorm { layer } => {
                let meta = match &node.meta {
                    NodeMeta::FusedQkvNorm(m) => m,
                    other => {
                        return Err(format!(
                            "fused_qkv_norm node missing FusedQkvNormMeta: {other:?}"
                        ))
                    }
                };
                let nt = node.out_shape[1];
                if nt != 1 {
                    return Err(format!(
                        "cuda: {}: FusedQkvNorm is decode (nt==1) only, got nt={nt}",
                        node.name
                    ));
                }
                if !matches!(meta.rope_style, RopeStyle::NonInterleaved) {
                    return Err(format!(
                        "cuda: {}: fused qkv norm rope style {:#?} not supported (this fused \
                         epilogue is neox-only; the standalone rope handles both, #735)",
                        node.name, meta.rope_style
                    ));
                }
                // The per-head norm reuses the float4 `rms_norm` kernel, so a
                // head dim it cannot stride is refused here (the same guard as
                // `Op::QkNorm`'s arm), never silently scalarized.
                if meta.hd == 0 || meta.hd % 4 != 0 {
                    return Err(format!(
                        "cuda: {}: fused qkv norm head dim {} must be a nonzero multiple of 4 \
                         (float4 rms_norm kernel)",
                        node.name, meta.hd
                    ));
                }
                if meta.nqt != meta.nh * meta.hd || meta.nkt != meta.nk * meta.hd {
                    return Err(format!(
                        "cuda: {}: fused qkv norm sections nqt={} nkt={} do not match nh*hd={} \
                         nk*hd={}",
                        node.name,
                        meta.nqt,
                        meta.nkt,
                        meta.nh * meta.hd,
                        meta.nk * meta.hd
                    ));
                }
                if meta.nqt == 0 || meta.nkt == 0 {
                    return Err(format!(
                        "cuda: {}: fused qkv norm needs non-empty q and kv sections (nqt={}, \
                         nkt={})",
                        node.name, meta.nqt, meta.nkt
                    ));
                }
                let od_total = meta.nqt + 2 * meta.nkt;
                let qn = self.norm_weight_named(
                    &node.name,
                    meta.q_norm_name.as_deref(),
                    meta.hd,
                    "attn_q_norm",
                )?;
                let kn = self.norm_weight_named(
                    &node.name,
                    meta.k_norm_name.as_deref(),
                    meta.hd,
                    "attn_k_norm",
                )?;
                match &meta.weights {
                    FusedQkvNormWeights::Concat {
                        weight,
                        weight_ttype,
                    } => {
                        // The packed epilogue quantizes whole 32-element blocks,
                        // so a width that is not a multiple of 32 would silently
                        // drop its tail. `ensure_kv`'s `check_width` already
                        // refuses such a region for the store node; this arm is
                        // its own consumer, so it repeats the invariant rather
                        // than trusting the caller.
                        if self.kv_layout == crate::cuda::KV_LAYOUT_Q8_0 && meta.nkt % 32 != 0 {
                            return Err(format!(
                                "cuda: {}: packed KV needs a cell width that is a multiple of 32 \
                                 (32-element Q8_0 blocks), got nkt={} (hd={} nk={})",
                                node.name, meta.nkt, meta.hd, meta.nk
                            ));
                        }
                        let wptr = self.state.get_weight_ptr(weight).ok_or_else(|| {
                            format!(
                                "cuda: qkv weight '{}' not registered on CUDA ({})",
                                weight, node.name
                            )
                        })?;
                        // 1) concat matmul: x × [wq|wk|wv] → q|k|v concat buffer
                        self.state.matmul_f32_ptr_layout(
                            wptr,
                            *weight_ttype,
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of_ref(out_buf)?,
                            od_total,
                            meta.in_dim,
                            nt,
                            self.state.is_weight_padded(weight),
                        )?;
                        // 2) per-head Q/K RMSNorm + no-bias rope + K/V store.
                        //    The q rows start at offset 0, the k rows at `nqt`
                        //    f32 words, the v rows at `nqt + nkt`.
                        let q_ptr = self.ptr_of_ref(out_buf)? as *mut f32;
                        let (k_sec, v_sec) =
                            unsafe { (q_ptr.add(meta.nqt), q_ptr.add(meta.nqt + meta.nkt)) };
                        let (k_id, v_id) = kv_pair
                            .ok_or_else(|| format!("KV regions for layer {layer} not allocated"))?;
                        if self.kv_layout == crate::cuda::KV_LAYOUT_Q8_0 {
                            // Packed q8_0 cell: the per-block quantizing epilogue
                            // needs the norm applied first (two `rms_norm`
                            // launches, unchanged from #200/#144).
                            self.state.rms_norm(
                                q_ptr as *mut std::ffi::c_void,
                                Some(qn),
                                q_ptr as *mut std::ffi::c_void,
                                meta.hd,
                                meta.nh,
                                meta.eps,
                            );
                            self.state.rms_norm(
                                k_sec as *mut std::ffi::c_void,
                                Some(kn),
                                k_sec as *mut std::ffi::c_void,
                                meta.hd,
                                meta.nk,
                                meta.eps,
                            );
                            let pos = self.positions_i32(in_bufs[1].id)?;
                            let cells = self.positions_i32(in_bufs[2].id)?;
                            self.state.attn_rope_store_q8_0(
                                q_ptr as *mut std::ffi::c_void,
                                k_sec as *const std::ffi::c_void,
                                v_sec as *const std::ffi::c_void,
                                self.ptr_of(k_id)?,
                                self.ptr_of(v_id)?,
                                meta.nqt,
                                meta.nkt,
                                meta.hd,
                                meta.freq_base,
                                meta.freq_scale,
                                freqs_arg(meta.freqs.as_deref()),
                                pos,
                                cells,
                                self.kv_row_bytes(meta.nkt),
                            );
                        } else {
                            // #1135: one epilogue launch for the per-head Q/K
                            // RMSNorm (same shared helpers as `rms_norm_f32`),
                            // the no-bias rope and the K/V store. Q is roped in
                            // place; K/V are not written back because attention
                            // reads the persistent regions.
                            let pos = self.positions_i32(in_bufs[1].id)?;
                            let cells = self.positions_i32(in_bufs[2].id)?;
                            self.state.attn_norm_rope_store(
                                q_ptr as *mut std::ffi::c_void,
                                k_sec as *const std::ffi::c_void,
                                v_sec as *const std::ffi::c_void,
                                qn,
                                kn,
                                self.ptr_of(k_id)?,
                                self.ptr_of(v_id)?,
                                meta.nqt,
                                meta.nkt,
                                meta.hd,
                                meta.eps,
                                meta.freq_base,
                                meta.freq_scale,
                                freqs_arg(meta.freqs.as_deref()),
                                pos,
                                cells,
                                self.kv_layout,
                            );
                        }
                        Ok(())
                    }
                    FusedQkvNormWeights::Mixed {
                        q_weight,
                        k_weight,
                        v_weight,
                        q_ttype,
                        k_ttype,
                        v_ttype,
                    } => {
                        if self.kv_layout == crate::cuda::KV_LAYOUT_Q8_0 {
                            return Err(format!(
                                "cuda: {}: the mixed-quant FusedQkvNorm epilogue has no packed \
                                 Q8_0 KV arm (#1109); a packed cache keeps the unfused chain",
                                node.name
                            ));
                        }
                        if in_bufs[0].len < meta.in_dim * nt || out_buf.len < od_total * nt {
                            return Err(format!(
                                "cuda: {}: buffer size mismatch for mixed QKV [{}x{}] x nt={nt} \
                                 (x has {} values, out has {}, need x>={}, out>={})",
                                node.name,
                                od_total,
                                meta.in_dim,
                                in_bufs[0].len,
                                out_buf.len,
                                meta.in_dim * nt,
                                od_total * nt
                            ));
                        }
                        let wq = self.state.get_weight_ptr(q_weight).ok_or_else(|| {
                            format!(
                                "cuda: qkv weight '{}' not registered on CUDA ({})",
                                q_weight, node.name
                            )
                        })?;
                        let wk = self.state.get_weight_ptr(k_weight).ok_or_else(|| {
                            format!(
                                "cuda: qkv weight '{}' not registered on CUDA ({})",
                                k_weight, node.name
                            )
                        })?;
                        let wv = self.state.get_weight_ptr(v_weight).ok_or_else(|| {
                            format!(
                                "cuda: qkv weight '{}' not registered on CUDA ({})",
                                v_weight, node.name
                            )
                        })?;
                        let x = self.ptr_of_ref(in_bufs[0])?;
                        let q_ptr = self.ptr_of_ref(out_buf)? as *mut f32;
                        let (k_sec, v_sec) = unsafe {
                            (
                                q_ptr.add(meta.nqt * nt),
                                q_ptr.add((meta.nqt + meta.nkt) * nt),
                            )
                        };
                        // 1) three separate matmuls into the q|k|v sections: the
                        //    same (od, id, nt, ttype, padded) dispatch as the
                        //    unfused chain's three MatMul nodes.
                        self.state.matmul_f32_ptr_layout(
                            wq,
                            *q_ttype,
                            x,
                            q_ptr as *mut std::ffi::c_void,
                            meta.nqt,
                            meta.in_dim,
                            nt,
                            self.state.is_weight_padded(q_weight),
                        )?;
                        self.state.matmul_f32_ptr_layout(
                            wk,
                            *k_ttype,
                            x,
                            k_sec as *mut std::ffi::c_void,
                            meta.nkt,
                            meta.in_dim,
                            nt,
                            self.state.is_weight_padded(k_weight),
                        )?;
                        self.state.matmul_f32_ptr_layout(
                            wv,
                            *v_ttype,
                            x,
                            v_sec as *mut std::ffi::c_void,
                            meta.nkt,
                            meta.in_dim,
                            nt,
                            self.state.is_weight_padded(v_weight),
                        )?;
                        // 2) one fused epilogue: per-head Q/K RMSNorm + no-bias
                        //    rope + K/V store.
                        let (k_id, v_id) = kv_pair
                            .ok_or_else(|| format!("KV regions for layer {layer} not allocated"))?;
                        let pos = self.positions_i32(in_bufs[1].id)?;
                        let cells = self.positions_i32(in_bufs[2].id)?;
                        self.state.attn_norm_rope_store(
                            q_ptr as *mut std::ffi::c_void,
                            k_sec as *const std::ffi::c_void,
                            v_sec as *const std::ffi::c_void,
                            qn,
                            kn,
                            self.ptr_of(k_id)?,
                            self.ptr_of(v_id)?,
                            meta.nqt,
                            meta.nkt,
                            meta.hd,
                            meta.eps,
                            meta.freq_base,
                            meta.freq_scale,
                            freqs_arg(meta.freqs.as_deref()),
                            pos,
                            cells,
                            self.kv_layout,
                        );
                        Ok(())
                    }
                }
            }
            Op::MatMul { transpose_b } => {
                if *transpose_b {
                    return Err(format!(
                        "cuda: {}: transposed matmul not supported",
                        node.name
                    ));
                }
                let meta = match &node.meta {
                    NodeMeta::MatMul(m) => m,
                    other => {
                        return Err(format!("matmul node missing MatMulMeta: {other:?}"));
                    }
                };
                let wptr = self
                    .state
                    .get_weight_ptr(&meta.weight_name)
                    .ok_or_else(|| {
                        format!(
                            "cuda: weight '{}' not registered on CUDA ({})",
                            meta.weight_name, node.name
                        )
                    })?;
                let (od, id) = (meta.out_dim, meta.in_dim);
                let nt = node.out_shape[1];
                // quant kernels address whole 32-element blocks; the F32×F32
                // kernel has no such constraint (vec path needs id % 8 == 0
                // and falls back to a scalar kernel otherwise)
                if meta.weight_ttype != crate::tensor::TensorType::F32 && id % 32 != 0 {
                    return Err(format!(
                        "cuda: {}: matmul input dim {id} is not a multiple of the 32-element quant block",
                        node.name
                    ));
                }
                if in_bufs[0].len < id * nt || out_buf.len < od * nt {
                    return Err(format!(
                        "cuda: {}: buffer size mismatch for [{od}x{id}] x nt={nt}",
                        node.name
                    ));
                }
                self.state.matmul_f32_ptr_layout(
                    wptr,
                    meta.weight_ttype,
                    self.ptr_of_ref(in_bufs[0])?,
                    self.ptr_of_ref(out_buf)?,
                    od,
                    id,
                    nt,
                    self.state.is_weight_padded(&meta.weight_name),
                )?;
                if let Some(bname) = &meta.bias_name {
                    let bptr = self.state.get_weight_ptr(bname).ok_or_else(|| {
                        format!(
                            "cuda: bias '{bname}' not registered on CUDA ({})",
                            node.name
                        )
                    })?;
                    // add_bias_f32's last argument is the ROW COUNT (nt), not
                    // the total element count — the kernel grid maps one block
                    // row per token (a wrong count writes out of bounds).
                    self.state
                        .add_bias_f32(self.ptr_of_ref(out_buf)?, bptr, od, nt);
                }
                Ok(())
            }

            Op::RoPE { style } => {
                // Both layouts are implemented in the kernel (#735): the fused
                // epilogues below stay NEOX-only, but the standalone rope serves
                // Llama 3.x's interleaved pairing.
                let meta = match &node.meta {
                    NodeMeta::Rope(m) => m,
                    other => return Err(format!("rope node missing RoPEMeta: {other:?}")),
                };
                if meta.hd == 0 || meta.hd % 2 != 0 {
                    return Err(format!(
                        "cuda: {}: rope head dim {} must be even",
                        node.name, meta.hd
                    ));
                }
                if in_bufs[0].id != out_buf.id {
                    self.copy_d2d(in_bufs[0], out_buf)?;
                }
                let nt = node.out_shape[1];
                let pos = self.positions_i32(in_bufs[1].id)?;
                self.state.rope_f32(
                    self.ptr_of_ref(out_buf)?,
                    meta.n_head,
                    meta.hd,
                    nt,
                    meta.freq_base,
                    meta.freq_scale,
                    freqs_arg(meta.freqs.as_deref()),
                    pos,
                    *style as i32,
                );
                Ok(())
            }

            Op::KvcacheStore { layer } => {
                let (k_id, v_id) =
                    kv_pair.ok_or_else(|| format!("KV regions for layer {layer} not allocated"))?;
                if out_buf.id != k_id {
                    return Err(format!(
                        "cuda: kv store output buffer {} is not the K region {k_id}",
                        out_buf.id
                    ));
                }
                let nkt = node.out_shape[0];
                if nkt == 0 || in_bufs[0].len % nkt != 0 {
                    return Err(format!(
                        "cuda: kv store k input {} elems not a multiple of nkt {nkt}",
                        in_bufs[0].len
                    ));
                }
                let nt = in_bufs[0].len / nkt;
                let pos = self.positions_i32(in_bufs[2].id)?;
                // Note: positions >= n_ctx are not validated here (device-side
                // data); the CPU backend checks them, the GPU backends trust
                // session-level clamping like Metal's store_kv dispatch.
                // 8b: f16 KV stores into the same persistent region viewed as
                // half (2 bytes/elem) — halves attention read bandwidth, same
                // trade-off as Metal's store_kv dispatch.
                let (sk, sv) = (self.ptr_of_ref(in_bufs[0])?, self.ptr_of_ref(in_bufs[1])?);
                let (dk, dv) = (self.ptr_of(k_id)?, self.ptr_of(v_id)?);
                // C4 S2b: the layout picks the store. `store_kv_q8_0` needs the
                // packed cell's byte width, which is the same number `ensure_kv`
                // sized the region with (`KvFormat::Q8_0.row_bytes(nkt)`).
                match self.kv_layout() {
                    crate::cuda::KV_LAYOUT_Q8_0 => {
                        let row_bytes = self.kv_row_bytes(nkt);
                        self.state.store_kv_q8_0(sk, dk, nkt, nt, row_bytes, pos);
                        self.state.store_kv_q8_0(sv, dv, nkt, nt, row_bytes, pos);
                    }
                    crate::cuda::KV_LAYOUT_F16 => {
                        self.state.store_kv_f16(sk, dk, nkt, nt, pos);
                        self.state.store_kv_f16(sv, dv, nkt, nt, pos);
                    }
                    _ => {
                        self.state.store_kv_f32(sk, dk, nkt, nt, pos);
                        self.state.store_kv_f32(sv, dv, nkt, nt, pos);
                    }
                }
                Ok(())
            }

            Op::Attn { .. } => {
                let meta = match &node.meta {
                    NodeMeta::Attn(m) => m,
                    other => return Err(format!("attn node missing AttnMeta: {other:?}")),
                };
                // Same kernel-invariant guards as Metal (docs/GPU_SAFETY.md):
                // the kernel strides KV by nk*hd, uses the query head dim, and
                // keeps hd/4 accumulators in registers (oc[32] → hd ≤ 128).
                if meta.nkt != meta.n_head_kv * meta.hd {
                    return Err(format!(
                        "cuda: attention nkt={} != n_head_kv*hd={} (kernel strides KV by nk*hd)",
                        meta.nkt,
                        meta.n_head_kv * meta.hd
                    ));
                }
                if meta.hd != meta.hd_kv {
                    return Err(format!(
                        "cuda: attention hd={} != hd_kv={} (kernel uses the query head dim)",
                        meta.hd, meta.hd_kv
                    ));
                }
                if meta.hd == 0 || meta.hd > 128 || meta.hd % 4 != 0 {
                    return Err(format!(
                        "cuda: attention head dim {} outside the kernel's supported range (multiple of 4, 1..=128)",
                        meta.hd
                    ));
                }
                if meta.n_head_kv == 0 || meta.n_head % meta.n_head_kv != 0 {
                    return Err(format!(
                        "cuda: attention n_head {} not divisible by n_head_kv {}",
                        meta.n_head, meta.n_head_kv
                    ));
                }
                let (k_id, v_id) = kv_pair
                    .ok_or_else(|| format!("KV regions for layer {} not allocated", meta.layer))?;
                let nt = node.out_shape[1];
                // Issue #122: the prefill entries index `q` as `nt` token rows of
                // `n_head * hd` (`fa_prefill_kv`: `q[t * nh * hd + h * hd + d]`), so a
                // q input shorter than that is an out-of-bounds device read. Refuse it
                // loudly here instead of letting the kernel do it: the fixture that
                // triggered #122 read ~7 MB past its q buffer and latched
                // `cudaErrorIllegalAddress` (700), which corrupted the CUDA context and
                // surfaced only later as a misleading "0 byte budget". The length contract
                // is `BufRef::len` (rule 13).
                let q_need = nt * meta.n_head * meta.hd;
                if in_bufs[0].len < q_need {
                    return Err(format!(
                        "cuda: attention q input has {} values but a {} token prefill needs \
                         n_tokens * n_head * hd = {q_need}; refusing rather than reading past \
                         the buffer (issue #122)",
                        in_bufs[0].len, nt
                    ));
                }
                // E1b: a multi-sequence node carries an explicit `[lo, hi)` span
                // (input 3) and runs the windowed kernel instantiations; every
                // other node is the causal case and reads `positions` (input 2)
                // exactly as before — same kernels, same instructions, same
                // captures. The bound still never crosses to the host
                // (precondition for CUDA Graph replay, Phase 7d).
                let windowed = matches!(
                    &node.op,
                    Op::Attn {
                        explicit_span: true,
                        ..
                    }
                );
                // C8b S2/S4: an explicit window is either one `(lo, hi)` pair per
                // query (`attn_span`) or `KV_MAP_MAX_SPANS` `(cell, len)` runs per
                // query (`kv_map`) — the **size** says which, and each mode is its own
                // kernel instantiation. A size that matches neither is refused rather
                // than mis-strided: a `(cell, len)` pair read as `(lo, hi)` would
                // attend to the wrong rows silently.
                let mode = if !windowed {
                    crate::cuda::AttnWindow::Causal
                } else if in_bufs[3].len == 2 * nt {
                    crate::cuda::AttnWindow::Span
                } else if in_bufs[3].len == nt * super::kvcache::KV_MAP_MAX_SPANS * 2 {
                    crate::cuda::AttnWindow::Map
                } else {
                    return Err(format!(
                        "cuda: attention window input has {} values; one query needs either a \
                         single (lo, hi) pair ({}) or {} (cell, len) runs ({})",
                        in_bufs[3].len,
                        2 * nt,
                        super::kvcache::KV_MAP_MAX_SPANS,
                        nt * super::kvcache::KV_MAP_MAX_SPANS * 2
                    ));
                };
                let bound_buf = if windowed { in_bufs[3] } else { in_bufs[2] };
                let pos = self.positions_i32(bound_buf.id)?;
                // 8d: decode (nt == 1) uses split-K flash-decoding — the
                // single-warp kernel leaves the GPU idle at nt == 1 (nsys:
                // 48% of the 7B decode step at 2K ctx). Fixed grid +
                // device-side range split keeps CUDA Graph capture valid;
                // the partials scratch is size-stable (nh/hd constants).
                if nt == 1 {
                    // #1200/#1201: the D3-4 L1 dual dispatch covers the causal
                    // hd == 128 decode path (f16 KV since #1200, packed q8_0 KV
                    // since #1201); the host knows nkv from the #862 positions
                    // hint and launches only the live sibling.
                    let attn_regime = self.decode_attn_regime(meta.hd, windowed);
                    if self.capturing.is_some() {
                        // The regime is baked into a captured graph; record the
                        // constraint so a later positions bound can invalidate it.
                        self.capture_attn_regime |= attn_regime_constraint(attn_regime);
                    }
                    // #1185: when the attention output is only consumed by
                    // pad40-plane decode MatMuls, the combine epilogue also
                    // quantizes it and records the plane for the following
                    // `attn_output` MatMul (the MmqCache clear at this node's
                    // start has already run; the MatMul preserves the entry).
                    if self.decode_attn_pad40_ok(node.id)
                        && !crate::cuda::CudaState::no_decode_a_fuse()
                    {
                        self.state.gqa_attn_split_quant(
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of(k_id)?,
                            self.ptr_of(v_id)?,
                            self.ptr_of_ref(out_buf)?,
                            pos,
                            mode.code(),
                            meta.n_head,
                            meta.n_head_kv,
                            meta.hd,
                            meta.scale,
                            self.kv_layout(),
                            self.kv_row_bytes(meta.nkt),
                            attn_regime,
                        );
                    } else {
                        self.state.gqa_attn_split(
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of(k_id)?,
                            self.ptr_of(v_id)?,
                            self.ptr_of_ref(out_buf)?,
                            pos,
                            mode.code(),
                            meta.n_head,
                            meta.n_head_kv,
                            meta.hd,
                            meta.scale,
                            self.kv_layout(),
                            self.kv_row_bytes(meta.nkt),
                            attn_regime,
                        );
                    }
                    return Ok(());
                }
                // doc 94: verify shapes (1 < nt <= 16) route through the
                // batched split path — bitwise-equal per position to the
                // nt=1 decode path (the greedy identity). The incumbent
                // single-warp-per-(token, head) kernel walks the keys with
                // a different reduction schedule, which flipped argmax on
                // near-ties and made spec output diverge from sequential
                // greedy decode. Prefill (nt > 16) keeps the incumbent.
                //
                // C4 S2b: a **packed** cache does not take this path. The batched
                // split kernel's whole purpose is that unmeasured-here bitwise
                // identity, so instead of claiming it for Q8_0, the verify band
                // falls through to `gqa_attn_f32` — and a speculative session
                // refuses a packed cache outright (`spec::draft` load gate), because
                // its greedy identity would no longer be the thing this kernel
                // guarantees.
                if nt <= 16 && self.kv_layout() != crate::cuda::KV_LAYOUT_Q8_0 {
                    self.state.gqa_attn_split_batched(
                        self.ptr_of_ref(in_bufs[0])?,
                        self.ptr_of(k_id)?,
                        self.ptr_of(v_id)?,
                        self.ptr_of_ref(out_buf)?,
                        pos,
                        mode.code(),
                        meta.n_head,
                        meta.n_head_kv,
                        meta.hd,
                        meta.scale,
                        self.kv_layout() == crate::cuda::KV_LAYOUT_F16,
                        nt,
                    );
                    return Ok(());
                }
                // nt > 16 (prefill): FA-style tiled attention (f16 tile staging,
                // tensor-core QK^T/P·V) for the f16 and packed layouts alike —
                // #144 item 3 stages a packed cell by dequantizing it into the
                // same f16 tile, with the general layout-tagged kernel as the
                // documented fallback. f32 stays on the general kernel (its
                // staging would round the cache to f16 for no reason).
                if self.kv_layout() != crate::cuda::KV_LAYOUT_F32 {
                    // #1005: the attention producer may fuse its q8_0 panel
                    // plane only when every consumer is a q8_0 MatMul and the
                    // causal prefill can reach the fused epilogue on the
                    // effective KV layout (f16 or q8_0 directly, or packed KV
                    // through the staged f16 route). The gates stay in this
                    // prefill-only branch so decode and the verify band pay
                    // nothing.
                    let q80_fuse_ok = nt > 16
                        && !windowed
                        && self.fused_a_q80_ok(node.id)
                        && self.state.mmq_q80_swz_fusion_enabled()
                        && (meta.n_head * meta.hd) % 256 == 0;
                    let q80_skip_ok = q80_fuse_ok
                        && self.fused_a_q80_panel_ok(node.id)
                        && self.state.mmq_q80_swz_skip_f32_enabled();
                    // #1081/#1084: the K-quant/legacy attention-output
                    // pad40_t plane. The map is mode-1 eligible (whole-256
                    // strict window or #1084 legacy tail window); only
                    // whole-256 nodes are in the skip subset, so a tail node
                    // takes mode 1 even when the global policy requests mode 2.
                    // Runtime gates stay causal prefill, nt>16, hd 64/128,
                    // dim%32==0 and kd=8 (the raw-NB consumer path).
                    let pad40_mode = if nt > 16
                        && !windowed
                        && crate::config::get().mmq_raw_kd == 8
                        && (meta.hd == 64 || meta.hd == 128)
                        && (meta.n_head * meta.hd) % 32 == 0
                    {
                        self.pad40_producer_mode(node.id)
                    } else {
                        0
                    };
                    let pad40_fuse_ok = pad40_mode != 0;
                    let pad40_skip_ok = pad40_mode == 2;
                    // #858: the packed causal staging plane is sized from the KV
                    // region's row capacity. `kv_row_bytes` is one cell's byte
                    // width, so the division is exact for all three layouts; a
                    // zero-width region would be a build bug, and the method treats
                    // 0 as "unknown" (per-tile staging).
                    let cell_bytes = self.kv_row_bytes(meta.nkt);
                    let region_rows = if cell_bytes == 0 {
                        0
                    } else {
                        self.pool[k_id].bytes / cell_bytes
                    };
                    // #862/#1202: narrow the plane to the *window* the host
                    // announced for this forward (the arena is only an upper
                    // bound; at a 32k context it was 16x the prompt). The
                    // announcement is the scalar `positions_rows` — a causal
                    // prefill's positions; an explicit `attn_span`/`kv_map`
                    // window is not announced and keeps the arena. No fill yet
                    // → 0 → the arena, which is the pre-#862 behaviour.
                    let hint = if windowed { 0 } else { self.positions_rows };
                    let kv_rows = plane_rows(region_rows, hint);
                    // #862: a growth reallocates the scratch (the old pointer is
                    // freed), so a captured prefill holding it must re-capture —
                    // the same invalidation `pos_scratch`'s growth performs.
                    let plane_bytes = 2 * (kv_rows * meta.nkt * 2);
                    if plane_bytes > self.kv_stage_bytes {
                        self.kv_stage_bytes = plane_bytes;
                        self.pool_gen += 1;
                    }
                    if q80_fuse_ok {
                        self.state.gqa_attn_kv_prefill_q8(
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of(k_id)?,
                            self.ptr_of(v_id)?,
                            self.ptr_of_ref(out_buf)?,
                            pos,
                            mode.code(),
                            self.kv_layout(),
                            meta.n_head,
                            meta.n_head_kv,
                            meta.hd,
                            meta.scale,
                            self.kv_row_bytes(meta.nkt),
                            nt,
                            kv_rows,
                            q80_skip_ok,
                        );
                    } else if pad40_fuse_ok {
                        self.state.gqa_attn_kv_prefill_pad40(
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of(k_id)?,
                            self.ptr_of(v_id)?,
                            self.ptr_of_ref(out_buf)?,
                            pos,
                            mode.code(),
                            self.kv_layout(),
                            meta.n_head,
                            meta.n_head_kv,
                            meta.hd,
                            meta.scale,
                            self.kv_row_bytes(meta.nkt),
                            nt,
                            kv_rows,
                            pad40_skip_ok,
                        );
                    } else {
                        self.state.gqa_attn_kv_prefill(
                            self.ptr_of_ref(in_bufs[0])?,
                            self.ptr_of(k_id)?,
                            self.ptr_of(v_id)?,
                            self.ptr_of_ref(out_buf)?,
                            pos,
                            mode.code(),
                            self.kv_layout(),
                            meta.n_head,
                            meta.n_head_kv,
                            meta.hd,
                            meta.scale,
                            self.kv_row_bytes(meta.nkt),
                            nt,
                            kv_rows,
                        );
                    }
                } else {
                    self.state.gqa_attn_f32(
                        self.ptr_of_ref(in_bufs[0])?,
                        self.ptr_of(k_id)?,
                        self.ptr_of(v_id)?,
                        self.ptr_of_ref(out_buf)?,
                        pos,
                        mode.code(),
                        self.kv_layout(),
                        meta.n_head,
                        meta.n_head_kv,
                        meta.hd,
                        meta.scale,
                        self.kv_row_bytes(meta.nkt),
                        nt,
                    );
                }
                Ok(())
            }

            op => Err(format!(
                "cuda: op {op:?} has no kernel (stays on the CPU backend per supports_op)"
            )),
        }
    }

    fn state_free(ptr: *mut std::ffi::c_void) {
        <crate::cuda::CudaState>::cuda_free(ptr);
    }

    fn copy_d2d(&self, src: BufRef, dst: BufRef) -> Result<(), String> {
        let _bound = self.bind();
        let (s, d) = (self.ptr_of_ref(src)?, self.ptr_of_ref(dst)?);
        let (sb, db) = (src.len * 4, dst.len * 4);
        if sb != db {
            return Err(format!(
                "cuda: device copy size mismatch src {sb} vs dst {db} bytes"
            ));
        }
        self.state.copy_device_to_device(s, d, db);
        Ok(())
    }

    /// Decode an I32 input buffer (f32::from_bits bit patterns, alloc.rs
    /// fill_input_i32) into raw int32 on the device. The rope/store/attention
    /// kernels read `const int* positions`; one tiny elementwise pass keeps
    /// the whole path on-device — no host sync, and the pointer stays stable
    /// across steps (a precondition for CUDA Graph replay in Phase 7d).
    fn positions_i32(&mut self, id: usize) -> Result<*mut std::ffi::c_void, String> {
        // One staging buffer **per source input**, converted once per execution
        // window (#1142): a graph converts `positions` for the store and
        // `attn_span` for attention inside the same window, and sharing one
        // buffer made the second conversion clobber the first before its launch
        // ran (see the field comment). The memo is keyed by source buffer id, so
        // a hit reuses only that input's already-converted scratch.
        let src = self.ptr_of(id)?;
        let bytes = self.pool[id].bytes;
        // A hit is valid only in the execution window (`exec_gen`) and pool
        // generation (`pool_gen`) the conversion was recorded in, and only while
        // the scratch still covers the buffer. `write_host_window` drops the
        // entry of a buffer it overwrites; `synchronize()`/`retire()` advance
        // the generation at every window boundary.
        if let Some(&(ptr, have)) = self.pos_scratch.get(&id) {
            let hit = !ptr.is_null()
                && have >= bytes
                && self.pos_memo.get(&id).copied() == Some((self.exec_gen, self.pool_gen));
            #[cfg(test)]
            let hit = hit && self.pos_memo_enabled;
            if hit {
                return Ok(ptr);
            }
        }
        let slot = match self.pos_scratch.get(&id) {
            Some(&(ptr, have)) if have >= bytes && !ptr.is_null() => (ptr, have),
            _ => {
                if let Some((old, _)) = self.pos_scratch.remove(&id) {
                    if !old.is_null() {
                        Self::state_free(old);
                    }
                }
                let ptr = <crate::cuda::CudaState>::cuda_malloc(bytes);
                if ptr.is_null() {
                    return Err("cuda: positions scratch allocation failed".to_string());
                }
                // the freed scratch pointer may be embedded in captured graph
                // execs — invalidate them so they re-capture against the new
                // address (Phase 8 review)
                self.pool_gen += 1;
                self.pos_scratch.insert(id, (ptr, bytes));
                (ptr, bytes)
            }
        };
        self.state.bits_to_i32(src, slot.0, bytes / 4);
        self.pos_memo.insert(id, (self.exec_gen, self.pool_gen));
        #[cfg(test)]
        {
            self.pos_conversions += 1;
        }
        Ok(slot.0)
    }

    /// Resolve a NormMeta weight by name on the CUDA registry. Unlike Metal
    /// (which silently degrades to a weightless norm when the weight is not on
    /// the backend), a declared-but-missing weight is an invariant violation
    /// here and returns Err (docs/GPU_SAFETY.md).
    ///
    /// `elems` is the number of f32 elements the kernel will read (the norm
    /// dim). The type is part of the invariant: the rms_norm kernel indexes the
    /// weight as `d * 4` bytes, so a weight registered with a different length
    /// — an f16 norm (2 B/element) from a hand-made GGUF, which the f16 weight
    /// path has no kernel for (#169) — would read past its end silently. This
    /// returns Err instead, naming both lengths (kernel-invariant violations
    /// are refusals, never a silent wrong path).
    fn norm_weight(&self, node: &CNode, elems: usize) -> Result<*mut std::ffi::c_void, String> {
        let name = match &node.meta {
            NodeMeta::Norm(m) => m.weight_name.as_deref(),
            other => {
                return Err(format!(
                    "cuda: {} node missing NormMeta: {other:?}",
                    node.name
                ))
            }
        };
        self.norm_weight_named(&node.name, name, elems, "norm")
    }

    /// [`Self::norm_weight`] for a weight the node names inside its own metadata
    /// instead of a `NormMeta` (the fused QKV spine's `attn_q_norm` /
    /// `attn_k_norm`, #200). Same invariant: the weight must be registered and
    /// exactly `elems` f32.
    fn norm_weight_named(
        &self,
        node_name: &str,
        name: Option<&str>,
        elems: usize,
        what: &str,
    ) -> Result<*mut std::ffi::c_void, String> {
        let Some(name) = name else {
            return Err(format!(
                "cuda: {node_name} has no {what} weight (the CUDA rms_norm kernel requires one)"
            ));
        };
        let ptr = self
            .state
            .get_weight_ptr(name)
            .ok_or_else(|| format!("cuda: weight '{name}' not registered on CUDA ({node_name})"))?;
        let want = elems * 4;
        let got = self.state.weight_size(name);
        if got != Some(want) {
            return Err(format!(
                "cuda: {what} weight '{name}' is {} B but the rms_norm kernel reads {elems} f32 \
                 elements ({want} B) for '{node_name}'; the f16 weight path has no f16-norm \
                 kernel (#169)",
                got.map(|n| n.to_string())
                    .unwrap_or_else(|| "unregistered".to_string()),
            ));
        }
        Ok(ptr)
    }
}

/// F4: the CUDA capability matrix, as a free function.
///
/// This is the **authority** for the answer: the `Backend` trait method below
/// forwards to it (the function cannot take a `&self`), and assignment reads the
/// trait method. The registry does not carry a copy.
///
/// Capability matrix (docs/CUDA-BACKEND-DESIGN.md §4.3): the full per-layer
/// chain runs on CUDA, including the embedding/tail gather (7e③) and the
/// decode fusions FusedQKV/QkvBiasRopeStore/FusedQkvNorm/FusedFFN. Scale,
/// Softmax and BatchMatMul have no kernels and stay on the CPU backend;
/// weight-quant eligibility is the model-level
/// all-weights-registered gate. RoPE is gated to the neox
/// (non-interleaved) layout — the only style the supported architectures
/// emit.
pub fn supports_op(op: &Op, dtype: DType) -> bool {
    if dtype != DType::F32 {
        return false;
    }
    match op {
        Op::Input
        | Op::Add
        | Op::Mul
        | Op::Silu
        | Op::SwiGLU
        | Op::RmsNorm { .. }
        | Op::QkNorm { .. }
        | Op::MatMul { .. }
        | Op::Attn { .. }
        | Op::KvcacheStore { .. }
        | Op::KvcacheLoad { .. }
        | Op::View { .. }
        | Op::Reshape { .. }
        | Op::Permute { .. }
        // 7e③: row gather — the embedding (Embed meta, weight dequant by
        // type; weight-type support is enforced by the model-level gate,
        // which only admits F32/Q4_0/Q8_0/Q4_K/Q6_K tok_embd) and the
        // generic f32 tail gather (no meta). Removes the CPU round trips
        // around the prefill's embed and G3 tail reduction.
        // 7e⑤: decode FFN gate+up fusion — concat matmul + in-place
        // offset swiglu (the gu_concat_available / CParams.fuse_ffn
        // gates decide when the node is built).
        | Op::GetRows
        // D3-8: decode QKV fusion (G4 CUDA port) — concat matmul + fused
        // bias/rope/store epilogue (nt==1; the builder emits the node only
        // when the loader registered blk.{i}.attn_qkv, the same gate as
        // Metal — see qkv_concat_available / CParams.fuse_qkv).
        | Op::FusedQKV { .. }
        // D3-8: mixed-quant QKV epilogue (class 2) — same pointer-form
        // kernel as FusedQKV's epilogue on three separate matmul outputs
        | Op::QkvBiasRopeStore { .. }
        // #200/#1135: Qwen3's per-head Q/K-norm decode spine — concat matmul +
        // the no-bias rope/store epilogue (f32/f16 runs the fused
        // `attn_norm_rope_store`; packed q8_0 keeps two `rms_norm` launches +
        // `attn_rope_store_q8_0`). Metal's concat arm is unchanged.
        | Op::FusedQkvNorm { .. }
        | Op::FusedFFN => true,
        // MatMul ttype gating happens at the model level (weights must all
        // be registered on CUDA — same all-or-nothing rule as Metal).
        // #735: the standalone rope implements both pairings, so the layout is
        // not a capability limit any more (the fused epilogues still are NEOX).
        Op::RoPE { .. } => true,
        _ => false,
    }
}

/// F4: the fusion-pass capability, as a free function (see [`supports_op`]).
pub fn supports_fused(fused: &FusedOp) -> bool {
    // #1189: `AddRmsNorm` is the CUDA decode residual-add + RMSNorm rule
    // (`graph::add_rms`); it runs `add_rms_norm_quant_pad40` through the
    // two-input `Op::RmsNorm` arm.
    matches!(fused, FusedOp::SwiGLU | FusedOp::AddRmsNorm)
}

/// E1b: the attention kernels gained a windowed instantiation that reads the
/// `[lo, hi)` span, so CUDA can take a multi-sequence attention node.
pub const SUPPORTS_ATTN_SPAN: bool = true;

/// C4 S2b: CUDA reads a packed `q8_0` KV region. The kernels gained a layout tag
/// (`KV_LAYOUT_F32/F16/Q8_0`) and a byte-addressed row accessor (`kv_row` +
/// `kv4<LAYOUT>`), a `store_kv_q8_0` that uses the CPU's own quantizer, and a
/// `copy_cells` stride that leaves a word-padded packed cell alone. The dispatch
/// cuts (decode through the converted 1-warp split body with `rpw_gate = 0`; the
/// verify band and prefill through the layout-tagged general kernel; no fused QKV
/// epilogue) are stated in `docs/ARCHITECTURE-EXECUTION-PLAN.md` §5 C4 S2b.
pub const READS_PACKED_KV: bool = true;

/// C4 ([#843]/E1, [#844], ADR-0084): CUDA's fused QKV epilogue stores a
/// **packed** KV cell. `attn_bias_rope_store_q8_0` gives one thread a whole
/// `(head, 32-element K block)` and one V block, so it quantizes the cell's
/// blocks in place — 21.6 → 1.92 µs/layer, byte-identical output ([#843]/E1).
/// This is the *packed-store* half of the question and is deliberately distinct
/// from `supports_op(Op::FusedQKV)`, which Metal claims too: a backend may claim
/// the op and answer this `false` (ADR-0084 decision 2). Frozen `true` by
/// `graph::registry::tests::the_fused_epilogue_packed_kv_capability_is_the_registrys_answer`
/// so a refactor cannot silently take the fused packed path away.
///
/// [#843]: https://github.com/yusiwen/minfer/issues/843
/// [#844]: https://github.com/yusiwen/minfer/issues/844
pub const WRITES_PACKED_KV_FROM_FUSED_EPILOGUE: bool = true;

/// F5 ([#58]): registry hook **phase A** — enqueue one cross-backend staging
/// copy out of CUDA.
///
/// The device→host direction is the one with a device leg, and it is the whole
/// point of the ticket: before F5 the generic path read the source with
/// `copy_to_host`, which **synchronized the whole stream** and then issued a
/// blocking `cudaMemcpy` — two host stalls per staged input, per boundary. Here
/// the transfer is an `cudaMemcpyAsync` into a pinned slab plus a recorded event,
/// so the host is not blocked at all; `await_cross` below is where it waits, once,
/// at the documented point.
///
/// Every other destination **declines** (`Ok(false)`) and the allocator's
/// synchronous host round trip handles it exactly as before F5: a device→device
/// staging copy (unreachable today — `copy_across` early-returns when source and
/// destination backends match), CUDA→Metal on a macOS+CUDA build, and anything
/// else a future device adds. Declining is deliberate, not a silent fallback: the
/// allocator *does* perform that pair, just synchronously, and the boundary
/// counters record it as a blocking copy.
pub(crate) fn copy_cross(
    alloc: &mut GraphAllocator,
    uid: u64,
    node_id: NodeId,
    dst_backend: BackendTag,
) -> Result<bool, String> {
    if dst_backend != BackendTag::CPU {
        return Ok(false);
    }
    let src = alloc
        .node_buffer(node_id)
        .ok_or_else(|| format!("node {node_id} has no buffer"))?;
    let dst = alloc
        .cross_buffer(uid, node_id, dst_backend)
        .ok_or_else(|| format!("node {node_id} has no staging buffer on {dst_backend:?}"))?;
    // Resolve the source device pointer before borrowing the pool mutably (the
    // two borrows cannot be live at once).
    let src_ptr = alloc
        .cuda()
        .ok_or("CUDA backend not enabled")?
        .ptr_of_ref(src)? as *const std::ffi::c_void;
    let bytes = src.len * 4;
    alloc
        .cuda_mut()
        .ok_or("CUDA backend not enabled")?
        .enqueue_cross_host(uid, node_id, dst, src_ptr, bytes)?;
    alloc.cross_stats_mut().async_host_copies += 1;
    Ok(true)
}

/// F5 ([#58]): registry hook **phase B** — wait on the event phase A recorded.
///
/// This is the synchronization point the ticket's second acceptance line is
/// about: the D2H copy is in flight, and reading its destination before this wait
/// is a read of undefined data. `take_cross` waits on the recorded event (the
/// **only** host block in the async device→host path) and releases the slab, after
/// which the allocator publishes the bytes into the staging buffer the consumer
/// reads.
///
/// A no-op when this backend has no pending copy for `(uid, node, dst)` — the pair
/// declined phase A and the allocator's synchronous path already produced the
/// bytes.
pub(crate) fn await_cross(
    alloc: &mut GraphAllocator,
    uid: u64,
    node_id: NodeId,
    dst_backend: BackendTag,
) -> Result<(), String> {
    let Some(data) = alloc
        .cuda_mut()
        .ok_or("CUDA backend not enabled")?
        .take_cross(uid, node_id, dst_backend)?
    else {
        return Ok(());
    };
    // Copy out of the released slab before the mutable borrow below: the bytes are
    // already in host memory, so this is a plain memcpy, not a device transfer.
    let dst = alloc
        .cross_buffer(uid, node_id, dst_backend)
        .ok_or_else(|| format!("node {node_id} has no staging buffer on {dst_backend:?}"))?;
    alloc.cross_stats_mut().event_syncs += 1;
    alloc.write_cross_staging(dst, &data)
}

/// F4: this backend's registry entry (see `cpu_backend::entry`).
pub fn entry() -> super::registry::BackendEntry {
    use super::registry::{Backend as Handle, BackendCaps, BackendEntry, PRIORITY_CUDA};
    BackendEntry {
        handle: Handle::CUDA,
        name: "cuda",
        priority: PRIORITY_CUDA,
        caps: BackendCaps {
            reads_packed_kv: READS_PACKED_KV,
            writes_packed_kv_from_fused_epilogue: WRITES_PACKED_KV_FROM_FUSED_EPILOGUE,
        },
        pool: |a| a.cuda().map(|c| c as &dyn Backend),
        pool_mut: |a| a.cuda_mut().map(|c| c as &mut dyn Backend),
        // A borrowed `&[f32]` into device memory is not expressible, so the
        // trait's `read_host` is `None` and the pool's own stream-ordered
        // `copy_to_host` is the host-read path (F4: it is a registry hook for
        // exactly this reason).
        host_read: |a, id| a.cuda().and_then(|c| c.copy_to_host(id)),
        // F5: the split boundary's async staging copy. CUDA is the backend the
        // device leg of the ticket is asserted on: an `cudaMemcpyAsync` D2H into a
        // pinned slab plus a recorded event, waited on once at the boundary's
        // documented synchronization point. See `copy_cross` / `await_cross` above
        // for what each destination gets.
        copy_cross,
        await_cross,
        // #153: the answer is the **engine's** stamped format, not a process global
        // (C5 records it as the session's KV element type, so a packed session is
        // saved and resumed as Q8_0 — the container's FLAG_PACKED bit — and an f16
        // one is the separate gap [#130] tracks). Reading the allocator's stamp
        // rather than `cuda().kv_format()` matters because `kv_load` / `load_slots`
        // run **before** the first forward, when this backend has not been enabled:
        // `enable_cuda` builds its tag from this same stamp (`cuda::layout_of`), so
        // the two cannot disagree, and the pre-forward answer is the engine's.
        kv_format: |a| a.kv_format(),
        enable: |a| a.enable_cuda(),
        unavailable: || {
            if crate::cuda::CudaState::get().is_some() {
                None
            } else {
                Some("no CUDA device is available, or CUDA is disabled (MINFER_DISABLE_CUDA)")
            }
        },
    }
}

/// F4: register the CUDA backend (`--features cuda`).
pub fn register(registry: &mut super::registry::Registry) {
    registry.register_entry(entry());
}

/// #724: the `RopeFreqs` value a launch needs, with "no scaling" spelled as a
/// zero table (`n == 0`) so the kernel's branch — not a missing argument —
/// selects the unscaled expression.
fn freqs_arg(freqs: Option<&crate::vec_ops::RopeFreqs>) -> crate::vec_ops::RopeFreqs {
    freqs.copied().unwrap_or_default()
}

impl Backend for CudaBackend {
    fn supports_op(&self, op: &Op, dtype: DType) -> bool {
        supports_op(op, dtype)
    }

    fn supports_fused(&self, fused: &FusedOp) -> bool {
        supports_fused(fused)
    }

    fn supports_attn_span(&self) -> bool {
        SUPPORTS_ATTN_SPAN
    }

    /// Device bytes the CUDA weight registry holds (E4).
    fn weights_bytes(&self) -> usize {
        crate::cuda::CudaState::get().map_or(0, |c| c.weights_bytes())
    }

    fn reported_free_is_remaining(&self) -> bool {
        true
    }

    fn alloc_buffer(&mut self, size: usize) -> usize {
        let _bound = self.bind();
        let _sg = self.stream_guard(); // cudaMalloc syncs the device
        let bytes = size * 4;
        if let Some(pos) = self
            .free
            .iter()
            .position(|&id| self.pool[id].bytes == bytes)
        {
            let id = self.free.remove(pos);
            self.pool_gen += 1;
            return id;
        }
        // On OOM, cuda_malloc logs and returns null; the null buffer fails
        // cleanly (Err) at execute time via ptr_of — do NOT panic here: the
        // failure is recoverable and the caller names it, while a panic would
        // take the whole session down with it (no mutex is held: #188).
        let ptr = <crate::cuda::CudaState>::cuda_malloc(bytes);
        self.pool.push(CudaBuf { ptr, bytes });
        self.pool_gen += 1;
        self.pool.len() - 1
    }

    fn pool_len(&self) -> usize {
        self.pool.len()
    }

    fn free_buffer(&mut self, id: usize) {
        let _bound = self.bind();
        let _sg = self.stream_guard();
        // Recycle, never cudaFree here: persistent KV regions survive rebuilds
        // and the pool keeps freed device memory for reuse (CPU/Metal alike).
        if !self.free.contains(&id) {
            self.free.push(id);
        }
    }

    fn alloc_fresh(&mut self, size: usize) -> usize {
        // bypass the free list entirely (see Backend::alloc_fresh): the ids in
        // it are still referenced by node_to_buf and physically live during
        // the execute that follows
        let _sg = self.stream_guard(); // cudaMalloc syncs the device
        let bytes = size * 4;
        // On OOM, cuda_malloc logs and returns null; the null buffer fails
        // cleanly (Err) at execute time via ptr_of — do NOT panic here: the
        // failure is recoverable and the caller names it, while a panic would
        // take the whole session down with it (no mutex is held: #188).
        let ptr = <crate::cuda::CudaState>::cuda_malloc(bytes);
        self.pool.push(CudaBuf { ptr, bytes });
        self.pool_gen += 1;
        self.pool.len() - 1
    }

    fn execute_node(
        &mut self,
        node: &CNode,
        in_bufs: &[BufRef],
        out_buf: BufRef,
        kv_pair: Option<(usize, usize)>,
    ) -> Result<(), String> {
        let _bound = self.bind();
        let result = self.execute_node_inner(node, in_bufs, out_buf, kv_pair);
        // #162: drain the sticky required-launch record in BOTH arms. A launch
        // that failed for real set it (the C site has already printed the site,
        // the instantiation and `cudaGetErrorName`, and cleared the CUDA latch);
        // a required kernel must not let the op proceed with a stale output, so
        // the node fails here with the site's own message. Draining unconditionally
        // keeps a stale record from being blamed on the *next* node, and on the
        // `Err` arm the node's own error is the real one.
        let launch = self.state.take_launch_failure();
        match result {
            Ok(()) => match launch {
                Some(msg) => {
                    let e = format!(
                        "cuda: a required kernel launch failed in node {:?}: {msg} — the node \
                         produced no valid output (issue #162)",
                        node.op
                    );
                    if self.capturing.is_some() {
                        self.abort_capture(&e);
                    }
                    Err(e)
                }
                None => Ok(()),
            },
            Err(e) => {
                // A node error during an open capture window dooms the window:
                // the scheduler propagates before the boundary sync, so nothing
                // would close it — later input fills would be RECORDED into the
                // window and the eventual close would cache a multi-step graph
                // (double KV commit on every replay). Abort the window loudly.
                if self.capturing.is_some() {
                    self.abort_capture(&e);
                }
                Err(e)
            }
        }
    }

    /// C3: move KV rows inside one arena on the device (the compaction copy).
    ///
    /// Issued on the backend's own stream, so it is ordered after every kernel
    /// the previous forward launched — the compacted bytes are the ones the
    /// forwards wrote. Overlap is safe by the kernel's construction (ascending
    /// rows with a barrier), which is why this does not stage through a temp.
    fn copy_cells(
        &mut self,
        dst: BufRef,
        src: BufRef,
        dst_row: usize,
        src_row: usize,
        rows: usize,
        elems_per_cell: usize,
    ) -> Result<(), String> {
        let _bound = self.bind();
        if dst.id != src.id {
            return Err(format!(
                "cuda: copy_cells moves cells within one arena ({} -> {})",
                src.id, dst.id
            ));
        }
        let dst_ptr = self.ptr_of_ref(dst)?;
        let src_ptr = self.ptr_of_ref(src)? as *const std::ffi::c_void;
        // With an f16 KV cache the rows are stored as halves (`store_kv_f16` indexes
        // a row by `nkt` half slots), while the move kernel strides in **f32**
        // elements — the unit `elems_per_cell` is expressed in. A row is `nkt / 2`
        // f32 then, so passing `nkt` walked twice as far per row and every moved row
        // landed in the wrong cell: a copy-on-write or a compaction on an f16 device
        // silently corrupted the arena. (Found by the C8b S4 real-model gate on a
        // model whose KV is f16 — the copy gates all ran on an f32-KV model.)
        //
        // C4 S2b: a **packed** cell needs no conversion. The caller passes the
        // region's own `elems / n_ctx`, which `KvCache` sets to
        // `KvFormat::Q8_0.row_elems(nkt)` for a packed region — already a whole
        // number of f32 words, which is exactly the unit `kv_move_rows` strides in.
        // The move is therefore a plain word copy of the padded cell (the 2 bytes of
        // tail padding move with it, harmlessly). `cuda_f16_kv_cell_move_strides_by_row_bytes`
        // and its Q8_0 twin are the gates that pin both statements.
        let elems_per_cell = if self.kv_layout() == crate::cuda::KV_LAYOUT_F16 {
            (elems_per_cell / 2).max(1)
        } else {
            elems_per_cell
        };
        self.state
            .kv_move_rows(dst_ptr, src_ptr, dst_row, src_row, rows, elems_per_cell)
    }

    fn read_host(&self, _id: usize) -> Option<&[f32]> {
        // A staged D2H transfer cannot return a borrowed slice (this method
        // takes &self; the host staging buffer would escape its guard). Use
        // `copy_to_host` via alloc.rs's copy_to_cpu CUDA arm instead.
        None
    }

    fn write_host(&mut self, id: usize, data: &[f32]) -> Result<(), String> {
        let _bound = self.bind();
        // CUDA's fill has always allowed a prefix (the pool buffer may be longer
        // than the data), which is exactly the E4 S2 window contract at offset 0.
        self.write_host_window(id, 0, data)
    }

    /// E4 S2: pooled activation buffers are rounded to their size class, so a
    /// node writes its logical window into a buffer that may be longer; `offset`
    /// is that window's element offset (0 for an owning node, non-zero for a D1
    /// view).
    fn write_host_window(&mut self, id: usize, offset: usize, data: &[f32]) -> Result<(), String> {
        let _bound = self.bind();
        let _sg = self.stream_guard();
        let bytes = data.len() * 4;
        let base = offset * 4;
        let dst = self.ptr_of(id)?;
        let have = self.pool[id].bytes;
        if base.saturating_add(bytes) > have {
            return Err(format!(
                "cuda: buffer {id} too small: writing {bytes} bytes at offset {base} runs past {have} bytes"
            ));
        }
        // #1142: overwriting a pool buffer makes its memoized positions_i32
        // conversion stale. Drop the entry before the write so a direct-launch
        // step that fills new `positions`/`cells` without a window boundary
        // re-converts on its next consumer.
        self.pos_memo.remove(&id);
        // 7e⑥: pinned-staged async fill (same-stream ordering makes this
        // race-free with the kernels that read the input; the ring syncs
        // only if more than STAGING_SLOTS fills queue up without a sync).
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
        let dst = unsafe { (dst as *mut u8).add(base) as *mut std::ffi::c_void };
        self.state.write_input_async(src, dst);
        Ok(())
    }

    fn synchronize(&mut self) {
        let _bound = self.bind();
        if self.capturing.is_none() {
            let _sg = self.stream_guard();
        }
        // r49: the MMQ A-quantize memoization is bounded to ONE graph execution.
        // A split boundary / next execution reuses the same pool buffer ids for
        // different data, so the cached (src,nt,id) must not leak across it.
        self.state.clear_mmq_cache();
        // #1142: the positions_i32 memo has the same one-window lifetime as the
        // MMQ cache above — a split boundary / next execution may reuse the same
        // input and scratch buffer ids for different data. Advance the window
        // generation and drop the entries; `retire()` does the same for split
        // boundaries that do not block the host.
        self.exec_gen = self.exec_gen.wrapping_add(1);
        self.pos_memo.clear();
        self.close_capture_or_sync(true);
    }

    /// #138 ([#138]): the boundary close **without the host block**.
    ///
    /// Everything `synchronize` does that orders the following staging copies is
    /// still done — an open capture window is instantiated and launched (its
    /// launches are stream-ordered before the copies, which run on this same
    /// backend stream), and the MMQ memoization is dropped at the boundary exactly
    /// as before. What is *not* done is the `cudaStreamSynchronize`: the copies
    /// are already ordered behind this split's work by stream order, so blocking
    /// the host there buys nothing, and the one wait that is required (the
    /// device→host event) is deferred to the consumer's first read. Measured on
    /// the 0.5B mixed-offload gate: one full stream sync per boundary removed.
    ///
    /// [#138]: https://github.com/yusiwen/minfer/issues/138
    fn retire(&mut self) {
        let _bound = self.bind();
        if self.capturing.is_none() {
            let _sg = self.stream_guard();
        }
        self.state.clear_mmq_cache();
        // #1142: same one-window lifetime as `synchronize`; this CUDA split ends
        // here on the way to a cross-backend consumer.
        self.exec_gen = self.exec_gen.wrapping_add(1);
        self.pos_memo.clear();
        self.close_capture_or_sync(false);
    }

    fn graph_replay(&mut self, uid: u64, range: (usize, usize), nt_hint: Option<usize>) -> bool {
        let _bound = self.bind();
        self.graph_replay_step(uid, range, nt_hint)
    }
}

#[cfg(test)]
mod tests;
