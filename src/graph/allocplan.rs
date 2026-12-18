//! Size classes, the allocation plan and memory accounting (Phase E / ticket E4).
//!
//! The allocator used to do one thing at a time: walk the graph in build order and ask a
//! backend's pool for a buffer of exactly the size the node needs. Three consequences
//! (roadmap §2.3): a workload touching *k* activation shapes ends up with *k* sets of live
//! buffers, because an exact match never shares; nothing can answer "will this fit?"
//! before the device is touched (CUDA surfaced it as a null pointer at execute time); and
//! peak memory was not a number anyone could read.
//!
//! This module is the **reserve** half — a *pure* plan over `(size, first use, last use)`
//! intervals that assigns each activation a size class, recycles a class buffer once its
//! interval ends, and reports what the pool will have to hold. The **assign** half is the
//! allocator's pool loop, which asks for the class size; **the feasibility gate is
//! `GraphAllocator::alloc_in_pool`, per allocation** (`weights + pooled + this allocation
//! at its size class`, resolved through [`budget_decision`]) — *not* the pure plan.
//! `AllocPlan::plan` has no production caller: [#239] moved it (with `live_peak`) into
//! `graph/allocplan/tests.rs`, where it is the oracle the pool loop's numbers are checked
//! against. Whether the feasibility gate *should* run the plan is [#244]'s reported
//! question; the earlier wording claimed that gate for the plan, and [#244] corrected it.
//!
//! The class is a pure function of the size ([`class_size`]), which is what lets the plan
//! and the pool agree without a lookup table between them: the plan's aggregate numbers
//! (reserved bytes, live peak, how many buffers get recycled) are simulated in the test
//! oracle, and the pool rounds every request the same way.
//!
//! [#239]: https://github.com/yusiwen/minfer/issues/239
//! [#244]: https://github.com/yusiwen/minfer/issues/244

/// Smallest class, in f32 elements (1 KiB).
pub const CLASS_MIN: usize = 256;
/// Granularity above [`CLASS_MIN`], in f32 elements (16 KiB): a class never wastes more
/// than one step, and two shapes that differ by less than a step share a buffer.
pub const CLASS_GRAIN: usize = 4096;

/// The size class `elems` is rounded up to.
///
/// Below the grain the ladder is powers of two (the many small activations of a decode
/// step are cheap to share and expensive to round coarsely); above it, multiples of the
/// grain, so a 1.8 M-element prefill buffer wastes at most 16 KiB instead of up to 2x.
pub fn class_size(elems: usize) -> usize {
    let elems = elems.max(1);
    if elems <= CLASS_MIN {
        return CLASS_MIN;
    }
    if elems <= CLASS_GRAIN {
        return elems.next_power_of_two();
    }
    elems.div_ceil(CLASS_GRAIN) * CLASS_GRAIN
}

/// Bytes a class occupies (`4` bytes per f32 element).
pub fn class_bytes(elems: usize) -> usize {
    elems * std::mem::size_of::<f32>()
}

// ─── The device's own memory answer, made explicit (E4 / issue #122) ─────────────────

/// What a backend's device answered when asked how much memory it has free.
///
/// The distinction is the point. "The device reported N bytes free" and "the query
/// failed" are different facts, and collapsing them into `free = 0` turns a broken
/// query into a zero-byte budget: the E4 feasibility gate then refuses every later
/// allocation and its message blames the budget, hiding the real CUDA error behind a
/// number that was never measured. The outcome is a type so that collapse cannot
/// happen again by accident.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceMemory {
    /// The backend answered: `free` of `total` bytes.
    ///
    /// Two device queries construct this variant today — CUDA's `cudaMemGetInfo`
    /// (`cuda.rs`) and Metal's `recommendedMaxWorkingSetSize` (`metal/runtime.rs`,
    /// [#53]) — and the planner's own tests construct them. Their `free` means
    /// different things: Metal's is a **working-set cap** that resident weights are
    /// charged against, while CUDA's is what remains *after* resident weights,
    /// persistent KV and pooled buffers. The backend's
    /// `Backend::reported_free_is_remaining()` tells the E4 gate which reading applies
    /// ([#1038]); the enum itself stays one shape so Metal's tests and the offload
    /// readers do not fork.
    ///
    /// [#53]: https://github.com/yusiwen/minfer/issues/53
    /// [#1038]: https://github.com/yusiwen/minfer/issues/1038
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    Reported { free: usize, total: usize },
    /// The query itself failed. `code` is the backend's error code and `name` its
    /// symbolic name (for CUDA, `cudaGetErrorName`, e.g. `cudaErrorIllegalAddress`;
    /// Metal has no numeric code, so it uses `0` and names the reason in `name`).
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    QueryFailed { code: i32, name: String },
    /// There is no device state to ask (CPU, or a device whose state could not be
    /// created).
    NoDevice,
}

impl DeviceMemory {
    /// A one-line reason for a failed query, for a diagnostic that must name the real
    /// cause. `None` when the query succeeded or there was no device to query.
    pub fn failure_note(&self, what: &str) -> Option<String> {
        match self {
            DeviceMemory::QueryFailed { code, name } => {
                Some(format!("{what} failed with {name} (code {code})"))
            }
            DeviceMemory::Reported { .. } | DeviceMemory::NoDevice => None,
        }
    }
}

/// #862: the fraction of currently-free device memory a packed prefill's f16
/// staging plane may take. A plane is a *caching scratch*, not a requirement:
/// the per-tile route stages tile by tile without one, so a device under
/// pressure should spend its free memory on weights and pooled buffers first.
pub const KV_STAGE_FREE_DIVISOR: usize = 8;

/// #1038: the fraction of the **free** device memory that optional weight planes
/// (q6_K dpl/exp/dsc, q4_K/q5_K dsc, q8_0 p32/kmajor/pad48) must leave untouched
/// for persistent KV and the activation pool.
///
/// Optional planes are caching/pre-expansion copies, not requirements: every
/// consumer has a raw fallback. On a constrained device, consuming the last
/// quarter of free memory with planes turns a model that would fit into a full
/// device whose weight registration fails and whose allocator then refuses the
/// graph. The denominator is **free**, not total: on a unified-memory device
/// like GB10 a large page cache can leave only a fraction of total free, and a
/// quarter of total would reserve memory the device does not currently have.
pub const OPTIONAL_PLANE_RESERVE_DIVISOR: usize = 4;

/// #1038: may an optional weight plane of `extra` bytes be registered when `free`
/// bytes are currently free?
///
/// Keeps the pre-existing per-plane headroom (`extra / 4`) **and** a quarter of
/// the currently-free bytes for the KV cache and activation pool. This is the
/// fallback for direct registrations; a loader path charges planes against the
/// per-load cap sized from the load-start free bytes (see
/// `CudaState::begin_optional_plane_plan`). Pure, so the policy has pass/fail
/// cases without a device.
pub fn optional_plane_admitted(free: usize, extra: usize) -> bool {
    free > extra
        .saturating_add(extra / 4)
        .saturating_add(free / OPTIONAL_PLANE_RESERVE_DIVISOR)
}

/// #862: may the packed prefill allocate a staging plane of `need` bytes?
///
/// Pure, so the policy has pass/fail cases without a device. The branches follow
/// `budget_decision`'s rule for the same reason (#122): a **failed** query is not
/// a measurement, and turning it into "no memory" would refuse a scratch on a
/// device that may be perfectly usable — the scratch allocation itself is the
/// authority (its null return falls back to the per-tile route).
pub fn kv_stage_admitted(need: usize, mem: &DeviceMemory) -> bool {
    match mem {
        DeviceMemory::Reported { free, .. } => need <= free / KV_STAGE_FREE_DIVISOR,
        DeviceMemory::QueryFailed { .. } | DeviceMemory::NoDevice => true,
    }
}

/// The E4 activation budget decision for one backend.
///
/// `budget` is `None` for "unbounded" (CPU/Metal, or no device state) and `Some(n)`
/// for a number the gate may compare against. `note` carries the **reason** when the
/// number is not a measurement, so the caller can print why instead of letting a
/// fallback pass for one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetDecision {
    pub budget: Option<usize>,
    pub note: Option<String>,
}

/// Resolve a backend's activation budget from an explicit override and the device's
/// own memory answer, for callers that have no resident-weight term to charge.
///
/// A thin wrapper over [`budget_decision_accounted`] with `resident_weights = 0`,
/// `pooled_bytes = 0` and `remaining_free = false`, preserving the pre-#1038
/// signature for the pure tests and the Metal suite. The E4 gate calls
/// `budget_decision_accounted` directly because it knows the backend and its
/// resident bytes.
pub fn budget_decision(explicit: Option<usize>, mem: &DeviceMemory) -> BudgetDecision {
    budget_decision_accounted(explicit, mem, 0, 0, false)
}

/// Resolve a backend's activation budget from an explicit override and the device's
/// own memory answer. Pure, so the whole mapping is unit-tested with no device.
///
/// The rules, in order:
/// - an explicit `set_memory_budget` wins and is a measurement the caller chose; no note;
/// - a **working-set cap** (`Reported` with `remaining_free = false`, Metal) keeps the
///   pre-existing default, three quarters of it:
///   `weights + pooled + request <= cap * 3/4`;
/// - a **remaining-free** read (`Reported` with `remaining_free = true`, CUDA) is
///   already net of resident weights and persistent KV. Its envelope adds the resident
///   weights back once and takes three quarters of `free + pooled` — `pooled` was
///   deducted from `free` too, so adding it back keeps the envelope stable as the pool
///   grows: `weights + pooled + request <= weights + (free + pooled) * 3/4`. The
///   persistent KV stays counted once (it is inside `free`'s deduction, never added
///   back). The caller supplies `remaining_free` from
///   `Backend::reported_free_is_remaining()`;
/// - a **failed** query is not a measurement: it falls back to weights-only accounting
///   (an unbounded activation budget) and carries a note naming the real error. Refusing
///   every allocation instead would turn a broken accounting query into a total outage
///   of a device that may be perfectly usable — and the backend's own allocation is the
///   authority on whether memory exists;
/// - no device state is unbounded and silent (a CUDA graph without device state is a
///   configuration error the assignment pass catches).
pub fn budget_decision_accounted(
    explicit: Option<usize>,
    mem: &DeviceMemory,
    resident_weights: usize,
    pooled_bytes: usize,
    remaining_free: bool,
) -> BudgetDecision {
    if let Some(b) = explicit {
        return BudgetDecision {
            budget: Some(b),
            note: None,
        };
    }
    match mem {
        DeviceMemory::Reported { free, .. } => BudgetDecision {
            budget: Some(if remaining_free {
                // `free` is already net of resident weights, persistent KV and the
                // pool; the envelope charges the weights once and gives activations
                // three quarters of the pre-pool free bytes.
                resident_weights.saturating_add(free.saturating_add(pooled_bytes) / 4 * 3)
            } else {
                free / 4 * 3
            }),
            note: None,
        },
        DeviceMemory::QueryFailed { code, name } => BudgetDecision {
            budget: Some(usize::MAX),
            note: Some(format!(
                "the device free-memory query failed with {name} (code {code}); the E4 \
                 activation gate has no measured budget for this backend, so it charges \
                 weights only. The backend's own allocation is now the authority and will \
                 report the real error if the context is unusable"
            )),
        },
        DeviceMemory::NoDevice => BudgetDecision {
            budget: None,
            note: None,
        },
    }
}

#[cfg(test)]
mod tests;
