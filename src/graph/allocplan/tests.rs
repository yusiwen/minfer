//! `#[cfg(test)] mod tests` for `src/graph/allocplan.rs` — extracted so a non-test
//! build does not parse it. See the parent module for the docs.
use super::*;

/// Issue #122's gate: a failed device query must never become a zero budget.
///
/// The mutation this pins is the old
/// `device_memory().0 / 4 * 3` on a discarded return code: with `free` left at 0 by
/// a failed `cudaMemGetInfo`, that produced `Some(0)` and the E4 gate then refused
/// every later device allocation with "exceeds the 0 byte budget (0 MiB)".
#[test]
fn a_failed_device_query_is_not_a_zero_budget() {
    let failed = DeviceMemory::QueryFailed {
        code: 700,
        name: "cudaErrorIllegalAddress".to_string(),
    };
    let d = budget_decision(None, &failed);
    assert_ne!(
        d.budget,
        Some(0),
        "a failed query must not masquerade as a full device: {d:?}"
    );
    // The fallback is weights-only accounting (unbounded activations), so the gate
    // cannot refuse from a number that was never measured.
    assert_eq!(d.budget, Some(usize::MAX), "{d:?}");
    let note = d.note.expect("the fallback must carry its reason");
    assert!(note.contains("cudaErrorIllegalAddress"), "{note}");
    assert!(note.contains("700"), "the note must name the code: {note}");
    assert!(
        !note.contains("0 byte budget") && !note.contains("0 MiB"),
        "the note must name the cause, not a fabricated measurement: {note}"
    );
    // And the query outcome itself still exposes the real failure.
    assert_eq!(failed.free_bytes(), None);
    assert!(failed
        .failure_note("cudaMemGetInfo")
        .unwrap()
        .contains("cudaErrorIllegalAddress"));
}

/// The happy path is unchanged: a reported read keeps the exact pre-#122 default.
#[test]
fn a_reported_free_read_keeps_the_three_quarters_default() {
    let mem = DeviceMemory::Reported {
        free: 4 << 20,
        total: 8 << 20,
    };
    let d = budget_decision(None, &mem);
    assert_eq!(d.budget, Some(3 << 20));
    assert_eq!(d.note, None, "a measurement needs no note");
    assert_eq!(mem.free_bytes(), Some(4 << 20));
    assert_eq!(mem.failure_note("cudaMemGetInfo"), None);
    // Rounding is the pre-existing integer division, not a new formula.
    let odd = DeviceMemory::Reported {
        free: 4_000_001,
        total: 8 << 20,
    };
    assert_eq!(budget_decision(None, &odd).budget, Some(3_000_000));
}

/// A *measured* zero is a real zero and must still refuse: that is "the device is
/// full", which is exactly the case the gate exists for.
/// CUDA's `cudaMemGetInfo` reports bytes remaining after resident weights,
/// persistent KV and pooled buffers: `free` is already net of them. The envelope
/// adds the resident weights back once and three quarters of `free + pooled`, so
/// weights are charged once and the allowance is three quarters of the pre-pool
/// free bytes. The backend's `reported_free_is_remaining` flag selects this reading;
/// without it the working-set-cap rule is unchanged.
#[test]
fn a_remaining_free_read_charges_resident_weights_once() {
    let mem = DeviceMemory::Reported {
        free: 4 << 20,
        total: 16 << 20,
    };
    let weights = 6 << 20;
    // No pool yet: 6 MiB weights + 3/4 * 4 MiB allowance = 9 MiB envelope.
    let d = budget_decision_accounted(None, &mem, weights, 0, true);
    assert_eq!(d.budget, Some(9 << 20), "{d:?}");
    assert_eq!(d.note, None);
    // `free` was reduced by the pool too; adding `pooled` back keeps the envelope
    // fixed at weights + 3/4 * (pre-pool free) = 6 + 4.5 = 10.5 MiB.
    let d = budget_decision_accounted(None, &mem, weights, 2 << 20, true);
    assert_eq!(d.budget, Some(weights + (6 << 20) / 4 * 3), "{d:?}");
    // The same answer read as Metal's working-set cap ignores the weights/pool:
    // 3/4 * 4 MiB, the pre-existing rule.
    assert_eq!(
        budget_decision_accounted(None, &mem, weights, 2 << 20, false).budget,
        Some(3 << 20)
    );
    // An explicit budget still charges weights directly (and wins).
    assert_eq!(
        budget_decision_accounted(Some(7 << 20), &mem, weights, 2 << 20, true).budget,
        Some(7 << 20)
    );
    // A failed query remains unbounded with its reason; no weights are added.
    let failed = DeviceMemory::QueryFailed {
        code: 700,
        name: "cudaErrorIllegalAddress".to_string(),
    };
    let d = budget_decision_accounted(None, &failed, weights, 2 << 20, true);
    assert_eq!(d.budget, Some(usize::MAX));
    assert!(d.note.unwrap().contains("cudaErrorIllegalAddress"));
    assert_eq!(mem.free_bytes(), Some(4 << 20));
}

#[test]
fn a_measured_zero_free_read_is_still_a_zero_budget() {
    let full = DeviceMemory::Reported {
        free: 0,
        total: 8 << 20,
    };
    let d = budget_decision(None, &full);
    assert_eq!(d.budget, Some(0));
    assert_eq!(d.note, None, "a real measurement carries no excuse");
}

/// No device state is unbounded and silent, as before; an explicit override wins.
#[test]
fn no_device_state_and_an_explicit_budget_are_unchanged() {
    let d = budget_decision(None, &DeviceMemory::NoDevice);
    assert_eq!(d.budget, None);
    assert_eq!(d.note, None);
    // An explicit budget is the caller's number, taken as given on every outcome.
    for mem in [
        DeviceMemory::NoDevice,
        DeviceMemory::Reported { free: 0, total: 1 },
        DeviceMemory::QueryFailed {
            code: 700,
            name: "cudaErrorIllegalAddress".to_string(),
        },
    ] {
        assert_eq!(budget_decision(Some(4096), &mem).budget, Some(4096));
        assert_eq!(budget_decision(Some(4096), &mem).note, None);
    }
}

#[test]
fn the_ladder_rounds_up_without_wasting_a_step() {
    // Below the grain: powers of two, with a 1 KiB floor.
    assert_eq!(class_size(0), CLASS_MIN);
    assert_eq!(class_size(1), CLASS_MIN);
    assert_eq!(class_size(CLASS_MIN), CLASS_MIN);
    assert_eq!(class_size(CLASS_MIN + 1), 512);
    assert_eq!(class_size(1000), 1024);
    assert_eq!(class_size(CLASS_GRAIN), CLASS_GRAIN);
    // Above it: multiples of the grain, so the waste is under one step.
    assert_eq!(class_size(CLASS_GRAIN + 1), CLASS_GRAIN * 2);
    assert_eq!(
        class_size(14336),
        16384,
        "896 x 16 is one step over 3 grains"
    );
    for elems in [1usize, 257, 4095, 4097, 200_000, 1_835_008, 4_194_305] {
        let c = class_size(elems);
        assert!(c >= elems, "{c} < {elems}");
        assert!(
            c - elems < CLASS_GRAIN,
            "{elems} -> {c} wastes {} elements",
            c - elems
        );
    }
}

#[test]
fn two_shapes_in_one_class_share_a_buffer() {
    // 896 x 16 = 14336 and 896 x 17 = 15232 round to the same class, so the second
    // interval reuses the first one's buffer once it is free (the "no silent growth"
    // acceptance: the pool does not keep both).
    let a = 896 * 16;
    let b = 896 * 17;
    assert_eq!(class_size(a), class_size(b));
    let plan = AllocPlan::plan(&[(a, 0, 1), (b, 2, 3)]);
    assert_eq!(plan.buffers, 1, "{plan:?}");
    assert_eq!(plan.reused, 1);
    assert_eq!(plan.reserved_bytes, class_bytes(class_size(a)));
    // Overlapping lifetimes cannot share, so both are reserved.
    let plan = AllocPlan::plan(&[(a, 0, 5), (b, 2, 3)]);
    assert_eq!(plan.buffers, 2, "{plan:?}");
    assert_eq!(plan.reused, 0);
    assert_eq!(plan.reserved_bytes, 2 * class_bytes(class_size(a)));
}

#[test]
fn the_plan_is_deterministic_and_order_independent() {
    let a = 4096;
    let b = 8192;
    let one = AllocPlan::plan(&[(a, 0, 2), (b, 1, 3), (a, 4, 5)]);
    let two = AllocPlan::plan(&[(a, 0, 2), (b, 1, 3), (a, 4, 5)]);
    assert_eq!(one, two);
    // Intervals arriving out of step order are still placed in step order, so the
    // plan does not depend on how the caller enumerated them.
    let shuffled = AllocPlan::plan(&[(a, 4, 5), (b, 1, 3), (a, 0, 2)]);
    assert_eq!(shuffled.buffers, one.buffers);
    assert_eq!(shuffled.reused, one.reused);
    assert_eq!(shuffled.reserved_bytes, one.reserved_bytes);
}

#[test]
fn an_empty_plan_is_free() {
    let plan = AllocPlan::plan(&[]);
    assert_eq!(plan.buffers, 0);
    assert_eq!(plan.reserved_bytes, 0);
    assert_eq!(plan.live_peak_bytes, 0);
}

#[test]
fn the_live_peak_is_not_the_reserved_total() {
    // Three intervals of the same class, one at a time: the pool holds one buffer,
    // and the live peak is that one buffer too. Each interval's `first == last`, so
    // this case also pins `live_peak`'s two-pass order: a single pass would add and
    // remove the interval inside its step and report 0.
    let plan = AllocPlan::plan(&[(4096, 0, 0), (4096, 1, 1), (4096, 2, 2)]);
    assert_eq!(plan.buffers, 1);
    assert_eq!(plan.live_peak_bytes, class_bytes(4096));
    assert_eq!(plan.reserved_bytes, class_bytes(4096));
    assert_eq!(plan.reused, 2);
    // Two different classes alive at once: the peak is their sum, and it is the same
    // as the reserved total (nothing to recycle yet).
    let plan = AllocPlan::plan(&[(4096, 0, 1), (8192, 0, 1)]);
    assert_eq!(plan.live_peak_bytes, plan.reserved_bytes);
    // Two different classes whose lifetimes never overlap: both buffers are reserved
    // for the whole run, but only one is live at a time. This is the shape the two
    // numbers differ on — the assertion `plan` needs to make so that `live_peak`'s
    // arithmetic is observable at all ([#244]: before the fix the in-loop
    // `peak.max(live)` masked it and mutating `live += class_bytes(..)` to `+= 0`
    // left this test green).
    //
    // [#244]: https://github.com/yusiwen/minfer/issues/244
    let plan = AllocPlan::plan(&[(4096, 0, 1), (8192, 2, 3)]);
    assert_eq!(plan.buffers, 2);
    assert_eq!(plan.reserved_bytes, class_bytes(4096) + class_bytes(8192));
    assert_eq!(plan.live_peak_bytes, class_bytes(8192));
}

// ────────────────────────────────────────────────────────────────────────────
// #239: items moved out of `allocplan.rs` (bucket B of the dead-code census —
// every test caller already lives in this module's subtree).
// ────────────────────────────────────────────────────────────────────────────

impl DeviceMemory {
    /// The reported free bytes, or `None` when no measurement exists.
    ///
    /// Test-only (#239): driven by `allocplan::tests::a_reported_free_read_keeps_the_three_quarters_default`
    /// and `allocplan::tests::a_failed_device_query_is_not_a_zero_budget`.
    fn free_bytes(&self) -> Option<usize> {
        match self {
            DeviceMemory::Reported { free, .. } => Some(*free),
            DeviceMemory::QueryFailed { .. } | DeviceMemory::NoDevice => None,
        }
    }
}

/// The plan for one backend's activations.
///
/// Test-only (#239): the pure model the allocator's pool loop is checked against,
/// driven by `allocplan::tests::{two_shapes_in_one_class_share_a_buffer,
/// the_plan_is_deterministic_and_order_independent, an_empty_plan_is_free,
/// the_live_peak_is_not_the_reserved_total}`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct AllocPlan {
    /// Per interval, in the order given: the class it will be handed (elements).
    classes: Vec<usize>,
    /// Bytes the pool must be able to hold once every interval has been placed — the
    /// number the feasibility gate compares against the budget.
    reserved_bytes: usize,
    /// Peak bytes *live at one step* (what a shrinkable allocator would need).
    live_peak_bytes: usize,
    /// Distinct buffers the plan placed.
    buffers: usize,
    /// Intervals that reused a recycled buffer instead of a new one.
    reused: usize,
}

impl AllocPlan {
    /// Plan `intervals`, each `(size_elems, first_use, last_use)` with `first <= last`.
    ///
    /// Intervals are consumed in order of `first_use` (ties keep the input order, so the
    /// plan is deterministic); a buffer of class `c` freed at step `f` may be handed to
    /// the next interval of that class whose `first_use > f`. That is exactly the rule
    /// the pool's free list implements, which is why the plan's numbers are the pool's.
    ///
    /// Test-only (#239): driven by
    /// `graph::allocplan::tests::{two_shapes_in_one_class_share_a_buffer,
    /// the_plan_is_deterministic_and_order_independent, an_empty_plan_is_free,
    /// the_live_peak_is_not_the_reserved_total}`.
    fn plan(intervals: &[(usize, usize, usize)]) -> AllocPlan {
        let mut order: Vec<usize> = (0..intervals.len()).collect();
        order.sort_by_key(|&i| (intervals[i].1, i));
        // class -> the steps at which its placed buffers become free (unsorted; the sets
        // are tiny compared with the graph).
        let mut free: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        let mut classes = vec![0usize; intervals.len()];
        let mut reserved = 0usize;
        let mut buffers = 0usize;
        let mut reused = 0usize;
        for i in order {
            let (size, first, last) = intervals[i];
            let class = class_size(size);
            let slot = free.get_mut(&class).and_then(|f| {
                f.iter()
                    .position(|&free_at| free_at < first)
                    .map(|pos| f.swap_remove(pos))
            });
            match slot {
                Some(free_at) => {
                    reused += 1;
                    let _ = free_at;
                }
                None => {
                    buffers += 1;
                    reserved += class_bytes(class);
                }
            }
            free.entry(class).or_default().push(last);
            classes[i] = class;
        }
        // The live peak needs the free-at steps, not just the buffer count, so it is
        // recomputed over the same placement in step order. [#244]: this is the *only*
        // source of `live_peak_bytes`; the old in-loop `peak` tracked a `live` that never
        // decreased, so `peak == reserved_bytes` and `peak.max(live_peak(..))` could never
        // observe `live_peak` — the arithmetic and the assertion were both vacuous.
        let peak = live_peak(intervals, &classes);
        AllocPlan {
            classes,
            reserved_bytes: reserved,
            live_peak_bytes: peak,
            buffers,
            reused,
        }
    }
}

/// The live-bytes peak of a placement: walk the steps, adding each interval's class when
/// its lifetime starts and removing it when it ends — in two passes, so an interval whose
/// `first == last` is counted for its one step (a single pass adds and removes it within
/// the step and reports 0).
///
/// Test-only (#239): reached only through `AllocPlan::plan`.
fn live_peak(intervals: &[(usize, usize, usize)], classes: &[usize]) -> usize {
    if intervals.is_empty() {
        return 0;
    }
    let last_step = intervals.iter().map(|i| i.2).max().unwrap_or(0);
    let mut live = 0usize;
    let mut peak = 0usize;
    for step in 0..=last_step {
        for (i, &(_, first, _)) in intervals.iter().enumerate() {
            if first == step {
                live += class_bytes(classes[i]);
            }
        }
        peak = peak.max(live);
        for (i, &(_, _, last)) in intervals.iter().enumerate() {
            if last == step {
                live = live.saturating_sub(class_bytes(classes[i]));
            }
        }
    }
    peak
}

/// #862: the staging plane's budget rule — a reported free read caps it at an
/// eighth, and an unknown read attempts (the allocation is the authority).
#[test]
fn the_kv_stage_plane_needs_an_eighth_of_free_memory() {
    let reported = |free: usize| DeviceMemory::Reported {
        free,
        total: free * 2,
    };
    let eighth = 64 << 20;
    assert!(kv_stage_admitted(eighth, &reported(8 * eighth)));
    assert!(kv_stage_admitted(eighth - 1, &reported(8 * eighth)));
    assert!(!kv_stage_admitted(eighth + 1, &reported(8 * eighth)));
    // A device with no free memory admits nothing, and the boundary is inclusive.
    assert!(!kv_stage_admitted(1, &reported(0)));
    assert!(kv_stage_admitted(0, &reported(0)));
    // Unknown is not "zero" (#122's rule, in the reverse direction).
    let failed = DeviceMemory::QueryFailed {
        code: 700,
        name: "cudaErrorIllegalAddress".to_string(),
    };
    assert!(kv_stage_admitted(usize::MAX, &failed));
    assert!(kv_stage_admitted(usize::MAX, &DeviceMemory::NoDevice));
}

/// #1038: optional weight planes keep both the per-plane quarter headroom and a
/// quarter of the currently-free memory for KV and activations.
#[test]
fn optional_weight_planes_keep_a_device_quarter_reserve() {
    // 12 GB-class card: 12 GiB free leaves a 3 GiB reserve.
    let free = 12usize << 30;
    let extra = 100usize << 20;
    let need = extra + extra / 4;
    assert!(optional_plane_admitted(free, extra));
    // Without the quarter-of-free reserve the old gate (free > need) admitted
    // this; that was the #1038 fill-the-card path.
    assert!(!optional_plane_admitted(need, extra));
    assert!(!optional_plane_admitted(need + need / 4, extra));
    // GB10 under page-cache pressure: 43 GiB free of 124 GiB total. The old
    // quarter-of-total reserve (31 GiB) rejected a 97 MiB plane even though
    // 43 GiB was free; the quarter-of-free reserve admits it.
    let gb10_free = 43usize << 30;
    let gb10_plane = 97usize << 20;
    assert!(optional_plane_admitted(gb10_free, gb10_plane));
    assert!(!optional_plane_admitted(gb10_free, gb10_free));
    // Saturation is safe for absurd sizes.
    assert!(!optional_plane_admitted(usize::MAX, usize::MAX));
    assert!(!optional_plane_admitted(1, usize::MAX));
}
