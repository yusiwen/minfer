//! Backend trait (Phase 2).
//!
//! Deviation from the plan's §3.5 sketch: `execute_node` takes `&mut self`
//! (the CPU backend mutates its own pool), and buffer ids are resolved inside
//! the backend's own pool. `read_host`/`write_host` give the allocator host
//! access (CPU: direct slices; GPU backends: staged copies at split
//! boundaries — Phase 3).

use super::ops::{FusedOp, Op};
use super::{BufRef, CNode, DType};

/// KV-region access: each layer owns two persistent regions (K and V).
/// Backends resolve the sibling buffer (e.g. the V region when executing
/// attention on the K view) from the `kv_pair` argument the scheduler passes
/// to `execute_node`.
pub trait KvProvider {
    /// (k_buf_id, v_buf_id) of a layer's persistent regions on this pool.
    fn kv_pair(&self, layer: usize) -> Option<(usize, usize)>;
}

pub trait Backend: Send + Sync {
    /// Op support by (op, dtype). `supports_fused` gates the fusion pass
    /// (Phase 4) so fused IR nodes are only produced when a kernel exists.
    fn supports_op(&self, op: &Op, dtype: DType) -> bool;
    fn supports_fused(&self, fused: &FusedOp) -> bool;

    /// Whether this backend bounds attention from the explicit `attn_span` input
    /// (E1) instead of deriving the causal window from `positions`.
    ///
    /// The default is `false` on purpose: a backend that has not been ported
    /// must never receive a multi-sequence attention node, and
    /// `GraphAllocator::supports` reads this instead of the backend's own
    /// source deciding (Metal is the unported one today — Phase G).
    fn supports_attn_span(&self) -> bool {
        false
    }

    /// Bytes this backend's registered weights occupy (E4's feasibility gate counts
    /// them against the budget). Defaults to 0: a backend that does not track its
    /// weights is not charged for them. Every backend that has weights overrides it —
    /// CPU (its tensor map), CUDA (`CudaState`'s registry) and, since
    /// [#299](https://github.com/yusiwen/minfer/issues/299), Metal (`MpsState`'s
    /// registry, mmap-backed `NoCopy` slices included).
    fn weights_bytes(&self) -> usize {
        0
    }

    /// Whether `models::device_memory()`'s reported `free` is bytes **remaining**
    /// after this backend's resident allocations (CUDA's `cudaMemGetInfo`) rather
    /// than a working-set cap resident weights are charged against (Metal's
    /// `recommendedMaxWorkingSetSize`). Defaults to `false`; the E4 gate uses this
    /// to count resident weights once (#1038).
    fn reported_free_is_remaining(&self) -> bool {
        false
    }

    /// Buffer pool: allocate / release a buffer of `size` f32 elements.
    fn alloc_buffer(&mut self, size: usize) -> usize;
    fn free_buffer(&mut self, id: usize);

    /// How many buffers the pool holds (never shrinks — the pool is the high-water mark).
    ///
    /// E4 S2 reads this to tell a *new* buffer from a recycled one: `pool_bytes` is the
    /// pool's resident total, so it must only grow when the pool actually grew.
    fn pool_len(&self) -> usize;

    /// Allocate a buffer that bypasses the recycle free list. Split-boundary
    /// staging needs this: at execute time the free list holds ids whose
    /// physical contents are still referenced by node_to_buf and get
    /// read/written later in the same execute — recycling one would clobber
    /// in-flight data. Fresh buffers enter the normal free list on
    /// free_buffer (at graph rebuild), where liveness recycling is safe.
    fn alloc_fresh(&mut self, size: usize) -> usize;

    /// Execute one node: inputs and output are [`BufRef`]s into this backend's
    /// pool. A reference carries an element `offset` and `len` (D1 views), so a
    /// backend must apply the offset when it resolves the buffer — an owning
    /// node's reference has `offset == 0`, and `len` is the node's **logical**
    /// element count, which since E4 S2 may be shorter than the pool buffer
    /// (rounded up to its size class). Only ever read/write `[offset, offset +
    /// len)`: the tail is another allocation's padding.
    ///
    /// `kv_pair` is the layer's (k, v) region buffer *ids* for KV ops (None for
    /// non-KV ops or when the layer has no regions); the persistent KV regions
    /// are never views, so they stay ids.
    ///
    /// The output buffer may alias an input buffer (liveness reuse, in-place
    /// ops, D1 views) — the backend must handle that safely.
    fn execute_node(
        &mut self,
        node: &CNode,
        in_bufs: &[BufRef],
        out_buf: BufRef,
        kv_pair: Option<(usize, usize)>,
    ) -> Result<(), String>;

    /// Move `rows` rows of `elems_per_cell` f32 elements between two rows of the
    /// **same** pool buffer — C3's compaction primitive.
    ///
    /// Contract: `dst_row` may be **below or above** `src_row`, and the two
    /// ranges may **overlap**, which is the entire point of the primitive — a
    /// compaction slides a run down into the lowest free gap (usually inside the
    /// same buffer), and C7b extends a run upward when it grows
    /// (`kv_set_cap_with_defrag`). The move must therefore be overlap-safe in
    /// **both** directions: walk the rows ascending when `dst_row <= src_row`
    /// and descending otherwise, so a row is never overwritten before it is
    /// read. A GPU backend cannot use a bulk device-to-device copy — CUDA
    /// documents overlapping `cudaMemcpyAsync` as undefined and Apple documents
    /// an overlapping same-buffer blit as undefined — so both walk rows. A
    /// backend that supports the KV ops but not this one returns `Err`: the
    /// compaction is then refused, never silently skipped (standing rule 2).
    ///
    /// The destination buffer may be larger than `rows * elems_per_cell`; only
    /// the named rows are touched, so a stale tail needs no clearing (the cell
    /// store marks the vacated cells free, and nothing addresses them).
    fn copy_cells(
        &mut self,
        dst: BufRef,
        src: BufRef,
        dst_row: usize,
        src_row: usize,
        rows: usize,
        elems_per_cell: usize,
    ) -> Result<(), String>;

    /// Host read/write of a pool buffer (for input filling and output
    /// extraction; GPU backends implement these as staged transfers).
    fn read_host(&self, id: usize) -> Option<&[f32]>;

    /// Write **exactly** `data` into pool buffer `id` — the contract for a
    /// buffer that is allocated at its exact size (persistent KV regions, split
    /// staging).
    fn write_host(&mut self, id: usize, data: &[f32]) -> Result<(), String>;

    /// Write `data` into the window of pool buffer `id` that starts at element
    /// `offset` (E4 S2).
    ///
    /// A pooled *activation* buffer is rounded up to its size class, so it is
    /// routinely longer than the node it serves: the node's logical length lives
    /// in its [`BufRef`], and this is the write that honours it. The check is
    /// `offset + data.len() <= <pool buffer elements>` — never equality — and
    /// `offset` may be non-zero for a view's window. A caller that wants the
    /// exact-length contract keeps using [`Self::write_host`].
    ///
    /// [`BufRef`]: super::BufRef
    fn write_host_window(&mut self, id: usize, offset: usize, data: &[f32]) -> Result<(), String>;

    /// Wait for async work to complete (CPU: no-op; Metal: submit the pending
    /// command buffer). Called after the last split and by
    /// [`Self::retire`]'s default body; only the Metal path and CUDA's drain
    /// invoke it today, so a CPU-only build never calls it.
    ///
    /// A backend that captured a CUDA Graph window for the current split must
    /// close it here (instantiate + launch the captured work once), because
    /// capture records launches without executing them.
    fn synchronize(&mut self);

    /// Retire this backend's split at a **cross-backend boundary** (#138),
    /// ordering the split's work before the staging copies that follow it.
    ///
    /// The default is the full [`Self::synchronize`]: a backend whose boundary
    /// work *is* a submission (Metal submits its pending command buffer) has
    /// nothing cheaper to give, and blocking there is not a defect — the host has
    /// to hand the batch over before the next split can start.
    ///
    /// CUDA overrides it, because its boundary close is already stream-ordered
    /// with the copies that follow (both run on the backend's own stream): the
    /// close must still happen — an open capture window must be instantiated and
    /// launched, and the MMQ memoization is bounded to one execution — but the
    /// host block that [`Self::synchronize`] adds orders nothing new. Deferring
    /// that block to the consumer's first read is the point of #138, and it is
    /// what lets the boundary's copies stay in flight while the consumer works.
    fn retire(&mut self) {
        self.synchronize();
    }

    /// Try to replay a previously captured graph for `(uid, range)` on this
    /// backend (Phase 7d, CUDA only). Returns `true` when the replay replaced
    /// the node loop — the scheduler then skips executing this split's nodes.
    ///
    /// Returning `false` may have armed or ENTERED capture mode for a future
    /// replay as a side effect (warmup bookkeeping internal to the backend);
    /// the window stays open until this split's `synchronize`. Implementations
    /// must keep captured pointers stable (pool ids never move memory) and
    /// re-capture when pool generation changed.
    ///
    /// Default: no capture support (CPU/Metal are no-ops).
    /// `nt_hint`: the graph's token count when it has matmul nodes
    /// (`capture_nt_hint()`), `None` otherwise. Backends that support graph
    /// capture (CUDA) use it to gate capture to decode-shaped graphs (8g①).
    ///
    /// CUDA-only surface: the sole caller (the scheduler's replay path) and
    /// the only override (CudaBackend) are both `#[cfg(feature = "cuda")]`,
    /// so the method itself is gated too — non-CUDA builds drop it (and its
    /// dead-code warning) entirely.
    #[cfg(feature = "cuda")]
    fn graph_replay(&mut self, _uid: u64, _range: (usize, usize), _nt_hint: Option<usize>) -> bool {
        false
    }
}
