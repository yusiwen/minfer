//! `#[cfg(test)] mod plane_report_tests` for `src/cuda.rs` — #1133.
//!
//! The optional-plane admission tally is the structured counterpart of the
//! #1038 skip log line: `minfer bench -o json` and `scripts/bench_matrix.py`
//! report it as `optional_planes` / `plane_skips`, and the README window
//! asserts zero skips. These two gates pin it:
//!
//! * `the_optional_plane_tally_aggregates_families_and_keeps_the_first_skip`
//!   is pure — it needs no device and runs on the always-on `--features cuda`
//!   test build;
//! * `the_optional_plane_report_tracks_admissions_and_skips` drives the real
//!   `plane_budget_ok` gate through a zero cap (skips) and a zero-raw plan
//!   (admit), then reads the process-wide `optional_plane_report()`. It skips
//!   without a device, like the sibling `q80_plane_lifecycle_tests`.

use super::*;

const CAP: OptionalPlanePlan = OptionalPlanePlan {
    cap_bytes: 1000,
    used_bytes: 400,
    raw_bytes: 5000,
    reserve_bytes: 2000,
    total_bytes: 12000,
    free_start_bytes: 9000,
};

#[test]
fn the_optional_plane_tally_aggregates_families_and_keeps_the_first_skip() {
    let mut tally = OptionalPlaneTally::default();
    assert!(tally.skip("q80_p32", "attn_k", 300, "cap 0 of 0 MiB"));
    assert!(!tally.skip("q80_p32", "attn_v", 400, "cap 0 of 0 MiB"));
    assert!(tally.skip("q6k_dpl", "ffn_down", 512, "cap 0 of 0 MiB"));
    tally.admit("q80_pad48");
    tally.admit("q80_pad48");
    tally.admit("q4k_dsc");

    let report = tally.report(Some(CAP));
    assert_eq!(report.skipped, 3);
    assert_eq!(report.admitted, 3);
    assert_eq!(
        report.admitted_families,
        vec![("q4k_dsc", 1), ("q80_pad48", 2)]
    );
    assert_eq!(
        report.load,
        Some(OptionalPlaneLoad {
            free_start_bytes: 9000,
            total_bytes: 12000,
            raw_bytes: 5000,
            reserve_bytes: 2000,
            cap_bytes: 1000,
            used_bytes: 400,
        })
    );
    // BTreeMap order: q6k_dpl before q80_p32. The first skip in the family owns
    // the tensor/need/reason; `count` covers the rest.
    assert_eq!(
        report.skipped_families,
        vec![
            OptionalPlaneSkip {
                family: "q6k_dpl",
                count: 1,
                first_tensor: "ffn_down".to_string(),
                first_need_bytes: 512,
                reason: "cap 0 of 0 MiB".to_string(),
            },
            OptionalPlaneSkip {
                family: "q80_p32",
                count: 2,
                first_tensor: "attn_k".to_string(),
                first_need_bytes: 300,
                reason: "cap 0 of 0 MiB".to_string(),
            },
        ]
    );
    // Without a plan the tallies still report (a direct-registration fallback).
    let no_plan = tally.report(None);
    assert_eq!(no_plan.load, None);
    assert_eq!(no_plan.skipped, 3);
}

/// Restores the load boundary for the next test: `begin_model(0)` clears the
/// plan and the tally and allocates nothing.
struct LoadReset;

impl Drop for LoadReset {
    fn drop(&mut self) {
        if let Some(state) = CudaState::get() {
            drop(state.begin_model(0));
        }
    }
}

#[test]
fn the_optional_plane_report_tracks_admissions_and_skips() {
    CudaState::init();
    let Some(state) = CudaState::get() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _load_guard = CudaState::model_load_guard();
    let _reset = LoadReset;

    // A clean boundary first: no plan, no tally -> the process-wide report is None.
    drop(state.begin_model(0));
    assert!(
        super::optional_plane_report().is_none(),
        "a load that never reached the optional-plane path must not report"
    );

    // Cap 0 (raw = usize::MAX) forces every request to skip; the first skip in
    // each family owns the tensor/need/reason, and count covers repeats.
    drop(state.begin_model(0));
    state.begin_optional_plane_plan(usize::MAX);
    assert!(!state.plane_budget_ok_for_test("q80_p32", "blk.0.attn_k", 128));
    assert!(!state.plane_budget_ok_for_test("q80_p32", "blk.0.attn_v", 256));
    assert!(!state.plane_budget_ok_for_test("q6k_dpl", "blk.0.ffn_down", 512));
    let report = super::optional_plane_report().expect("a load with skips reports");
    let load = report.load.expect("the loader set a plan");
    assert_eq!(load.cap_bytes, 0);
    assert_eq!(load.raw_bytes, usize::MAX);
    assert_eq!(report.skipped, 3);
    assert_eq!(report.admitted, 0);
    assert!(report.admitted_families.is_empty());
    let by_family: std::collections::BTreeMap<&str, &OptionalPlaneSkip> = report
        .skipped_families
        .iter()
        .map(|s| (s.family, s))
        .collect();
    let p32 = by_family["q80_p32"];
    assert_eq!(p32.count, 2);
    assert_eq!(p32.first_tensor, "blk.0.attn_k");
    assert_eq!(p32.first_need_bytes, 128);
    assert!(!p32.reason.is_empty());
    let dpl = by_family["q6k_dpl"];
    assert_eq!(dpl.count, 1);
    assert_eq!(dpl.first_tensor, "blk.0.ffn_down");

    // A fresh load with a zero-raw plan admits a small request; the previous
    // load's skips are gone.
    drop(state.begin_model(0));
    state.begin_optional_plane_plan(0);
    assert!(state.plane_budget_ok_for_test("q80_p32", "blk.1.attn_k", 1));
    let admitted = super::optional_plane_report().expect("an admission reports");
    assert_eq!(admitted.skipped, 0);
    assert_eq!(admitted.admitted, 1);
    assert_eq!(admitted.admitted_families, vec![("q80_p32", 1)]);
    assert!(admitted.skipped_families.is_empty());
    assert!(admitted.load.is_some());
}

/// #1151: the `q4k_dpl` family rides the same #1038/#1133 gate as every other
/// optional plane: a zero-cap load records the skip under its own family name
/// and builds no plane, while a zero-raw plan admits it and maps the dense
/// plane from the raw weight's device pointer.
#[test]
fn the_q4k_dpl_plane_skips_and_admits_like_every_optional_plane() {
    CudaState::init();
    let Some(state) = CudaState::get() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _load_guard = CudaState::model_load_guard();
    let _reset = LoadReset;

    if !state.q4k_dpl_available {
        // Tier gate (A2000/Turing): the default registration returns before the
        // budget query, so the existing optional-plane families keep their
        // budget and no tally event is recorded.
        let (od, id) = (4usize, 256usize);
        let raw = vec![0x11u8; od * (id / 256) * 144];
        drop(state.begin_model(0));
        state.register_weight("q4dpl_tier", &raw);
        state.register_weight_q4k_dpl("q4dpl_tier", &raw, od, id);
        let wp = state.get_weight_ptr("q4dpl_tier").expect("raw registered");
        assert!(
            !state.q4k_dpl.lock().unwrap().contains_key(&(wp as usize)),
            "a tier without q4k_dpl must not build the plane"
        );
        assert!(
            super::optional_plane_report().is_none(),
            "the tier gate returns before the budget query, so no tally is recorded"
        );
        return;
    }

    // 4 rows x 1 super-block: raw 4*144 B, dense plane 4 * 160 B
    // (`dpl_row = (nbe*144 + 31) & !31`).
    let (od, id) = (4usize, 256usize);
    let raw = vec![0x11u8; od * (id / 256) * 144];
    let need = od * ((id / 256 * 144 + 31) & !31);

    drop(state.begin_model(0));
    state.begin_optional_plane_plan(usize::MAX);
    state.register_weight("q4dpl_skip", &raw);
    state.register_weight_q4k_dpl("q4dpl_skip", &raw, od, id);
    let report = super::optional_plane_report().expect("a load with skips reports");
    let skip = report
        .skipped_families
        .iter()
        .find(|s| s.family == "q4k_dpl")
        .expect("the q4k_dpl skip carries its own family name");
    assert_eq!(skip.first_tensor, "q4dpl_skip");
    assert_eq!(skip.first_need_bytes, need);
    let wp = state.get_weight_ptr("q4dpl_skip").expect("raw registered");
    assert!(
        !state.q4k_dpl.lock().unwrap().contains_key(&(wp as usize)),
        "a skipped plane must not map the raw weight"
    );

    // A fresh load with a zero-raw plan admits the small request.
    drop(state.begin_model(0));
    state.begin_optional_plane_plan(0);
    state.register_weight("q4dpl_admit", &raw);
    state.register_weight_q4k_dpl("q4dpl_admit", &raw, od, id);
    let admitted = super::optional_plane_report().expect("an admission reports");
    assert_eq!(admitted.skipped, 0);
    assert_eq!(admitted.admitted, 1);
    assert_eq!(admitted.admitted_families, vec![("q4k_dpl", 1)]);
    let wp = state.get_weight_ptr("q4dpl_admit").expect("raw registered");
    assert!(
        state.q4k_dpl.lock().unwrap().contains_key(&(wp as usize)),
        "an admitted plane maps the raw weight's device pointer"
    );
}
