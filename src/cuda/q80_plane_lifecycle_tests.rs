//! `#[cfg(test)] mod q80_plane_lifecycle_tests` for `src/cuda.rs` — #1118.
//!
//! The Q8_0 optional prefill planes (`q80_pad48`, `q80_kmajor`) are keyed by the
//! raw weight's device pointer, which the CUDA allocator recycles after a model
//! is dropped. `forget_released` must drop a plane map entry when either the raw
//! key allocation or the plane allocation is released; otherwise a reload whose
//! second plane registration was skipped can be served a freed plane pointer.
//! `q80_kmajor_plane` must validate `(od, id)` like `q80_pad48_plane`.
//!
//! Both gates drive the real `CudaState` registration/release path with small
//! synthetic Q8_0 payloads, so they need no model file and skip without a device.

use super::*;

const FP_RELEASE: u64 = 0x1118_0001;
const FP_SKIP: u64 = 0x1118_0002;

/// Resets the per-load optional-plane plan after a test that forces a budget
/// skip. `begin_model(0)` clears the plan and starts a throwaway registration
/// with no allocations; dropping its handle releases nothing.
struct PlanePlanReset;

impl Drop for PlanePlanReset {
    fn drop(&mut self) {
        if let Some(state) = CudaState::get() {
            drop(state.begin_model(0));
        }
    }
}

fn raw_q80(od: usize, id: usize) -> Vec<u8> {
    vec![0u8; od * (id / 32) * 34]
}

/// A model release must drop every `q80_pad48` / `q80_kmajor` entry whose key or
/// plane allocation was freed, and `q80_kmajor_plane` must refuse a mismatched
/// shape instead of returning a plane that belongs to another geometry.
#[test]
fn q80_plane_maps_drop_on_model_release_and_kmajor_validates_shape() {
    CudaState::init();
    let Some(state) = CudaState::get() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _load_guard = CudaState::model_load_guard();
    let (od, id) = (64usize, 96usize);
    let raw = raw_q80(od, id);
    let name = format!("q1118rel{od}x{id}");
    let pad_name = format!("{name}\u{1}pad48");
    let kmaj_name = format!("{name}\u{1}kmaj");

    let model = state.begin_model(FP_RELEASE);
    let _reset = PlanePlanReset;
    state.begin_optional_plane_plan(0);
    state.register_weight(&name, &raw);
    state.register_weight_q80_pad48(&name, &raw, od, id);
    state.register_weight_q80_kmajor(&name, &raw, od, id);

    let wptr = state
        .get_weight_ptr(&name)
        .expect("the raw q8_0 weight must register") as usize;
    let pad_plane = state
        .get_weight_ptr(&pad_name)
        .expect("the pad48 plane must register") as usize;
    let kmaj_plane = state
        .get_weight_ptr(&kmaj_name)
        .expect("the kmajor plane must register") as usize;
    assert_eq!(
        state.q80_pad48_plane(wptr, od, id),
        Some(pad_plane as *const u8),
        "positive control: pad48 lookup must see the registered plane"
    );
    assert_eq!(
        state.q80_kmajor_plane(wptr, od, id),
        Some(kmaj_plane as *const u8),
        "positive control: kmajor lookup must see the registered plane"
    );
    assert!(
        state.q80_kmajor_plane(wptr, od + 1, id).is_none(),
        "q80_kmajor_plane must refuse a mismatched od"
    );
    assert!(
        state.q80_kmajor_plane(wptr, od, id + 32).is_none(),
        "q80_kmajor_plane must refuse a mismatched id"
    );
    assert!(
        state.q80_kmajor_plane(wptr, id, od).is_none(),
        "q80_kmajor_plane must refuse swapped (od, id)"
    );
    assert!(
        state.q80_pad48_plane(wptr, od + 1, id).is_none(),
        "control: q80_pad48_plane already refuses a mismatched od"
    );

    drop(model);
    assert!(
        state.q80_pad48_plane(wptr, od, id).is_none(),
        "model release must drop the freed pad48 plane from the map"
    );
    assert!(
        state.q80_kmajor_plane(wptr, od, id).is_none(),
        "model release must drop the freed kmajor plane from the map"
    );
    assert!(
        state.get_weight_ptr(&name).is_none()
            && state.get_weight_ptr(&pad_name).is_none()
            && state.get_weight_ptr(&kmaj_name).is_none(),
        "released registrations must leave the name map"
    );
}

/// A same-pointer reload whose second plane registration is skipped must not be
/// served the first model's freed plane. The pad48 arm skips through the
/// optional-plane budget (cap zero); the kmajor arm skips through the #1116
/// consumer gate (only the raw weight is registered). In both arms the first
/// release frees only the plane — the shared raw allocation stays live — so the
/// retain predicate must check the plane pointer, not only the raw key.
#[test]
fn q80_plane_maps_drop_on_a_skipped_reload() {
    CudaState::init();
    let Some(state) = CudaState::get() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _load_guard = CudaState::model_load_guard();

    // ── q80_pad48: second registration skipped by the optional-plane budget ──
    {
        let (od, id) = (64usize, 64usize);
        let raw = raw_q80(od, id);
        let name = format!("q1118bskip{od}x{id}");
        let pad_name = format!("{name}\u{1}pad48");

        let model_a = state.begin_model(FP_SKIP);
        let reset = PlanePlanReset;
        state.begin_optional_plane_plan(0);
        state.register_weight(&name, &raw);
        state.register_weight_q80_pad48(&name, &raw, od, id);
        let wptr = state
            .get_weight_ptr(&name)
            .expect("A's raw q8_0 weight must register") as usize;
        let plane_ptr = state
            .get_weight_ptr(&pad_name)
            .expect("A's pad48 plane must register") as usize;
        assert_eq!(
            state.q80_pad48_plane(wptr, od, id),
            Some(plane_ptr as *const u8),
            "positive control: A's pad48 plane is mapped"
        );

        // B is a reload of the same tensor (same fingerprint/name/size): the raw
        // registration reuses the same device allocation, while a zero-cap budget
        // skips B's pad48 plane. That is the same-pointer reload whose lookup must
        // not see A's stale plane.
        let model_b = state.begin_model(FP_SKIP);
        let raw_for_zero_cap = match state.device_memory() {
            crate::graph::allocplan::DeviceMemory::Reported { free, .. } => free,
            other => panic!("device_memory must report for the zero-cap setup; got {other:?}"),
        };
        state.begin_optional_plane_plan(raw_for_zero_cap);
        state.register_weight(&name, &raw);
        assert_eq!(
            state.get_weight_ptr(&name).map(|p| p as usize),
            Some(wptr),
            "the reload must reuse the same raw weight pointer"
        );
        let bytes_after_raw = state.weights_bytes();
        state.register_weight_q80_pad48(&name, &raw, od, id);
        assert_eq!(
            state.weights_bytes(),
            bytes_after_raw,
            "the zero-cap reload must skip the second pad48 plane registration"
        );

        // Clear the forced plan before any assertion can unwind; dropping A frees
        // the plane while B still owns the shared raw allocation.
        drop(reset);
        drop(model_a);
        assert_eq!(
            state.get_weight_ptr(&name).map(|p| p as usize),
            Some(wptr),
            "B must still own the shared raw weight after A's release"
        );
        assert!(
            state.q80_pad48_plane(wptr, od, id).is_none(),
            "releasing A must drop its pad48 map entry even though the raw key is still live"
        );
        assert!(
            state.get_weight_ptr(&pad_name).is_none(),
            "A's released pad48 registration must leave the name map"
        );
        drop(model_b);
        assert!(
            state.get_weight_ptr(&name).is_none(),
            "B's release must free the shared raw weight"
        );
        assert!(
            state.q80_pad48_plane(wptr, od, id).is_none(),
            "no stale pad48 entry may remain after B's release"
        );
    }

    // ── q80_kmajor: second registration skipped by the #1116 consumer gate ──
    {
        let (od, id) = (64usize, 128usize);
        let raw = raw_q80(od, id);
        let name = format!("q1118cskip{od}x{id}");
        let kmaj_name = format!("{name}\u{1}kmaj");

        let model_a = state.begin_model(FP_SKIP);
        state.begin_optional_plane_plan(0);
        state.register_weight(&name, &raw);
        state.register_weight_q80_kmajor(&name, &raw, od, id);
        let wptr = state
            .get_weight_ptr(&name)
            .expect("A's raw q8_0 weight must register") as usize;
        let plane_ptr = state
            .get_weight_ptr(&kmaj_name)
            .expect("A's kmajor plane must register") as usize;
        assert_eq!(
            state.q80_kmajor_plane(wptr, od, id),
            Some(plane_ptr as *const u8),
            "positive control: A's kmajor plane is mapped"
        );

        // B registers only the raw weight: the embedding-only consumer skip
        // (#1116) leaves the kmajor plane unregistered for the same raw pointer.
        let model_b = state.begin_model(FP_SKIP);
        state.register_weight(&name, &raw);
        assert_eq!(
            state.get_weight_ptr(&name).map(|p| p as usize),
            Some(wptr),
            "the consumer-skipped reload must reuse the same raw weight pointer"
        );

        drop(model_a);
        assert_eq!(
            state.get_weight_ptr(&name).map(|p| p as usize),
            Some(wptr),
            "B must still own the shared raw weight after A's release"
        );
        assert!(
            state.q80_kmajor_plane(wptr, od, id).is_none(),
            "releasing A must drop its kmajor map entry even though the raw key is still live"
        );
        assert!(
            state.get_weight_ptr(&kmaj_name).is_none(),
            "A's released kmajor registration must leave the name map"
        );
        drop(model_b);
        assert!(
            state.get_weight_ptr(&name).is_none(),
            "B's release must free the shared raw weight"
        );
        assert!(
            state.q80_kmajor_plane(wptr, od, id).is_none(),
            "no stale kmajor entry may remain after B's release"
        );
    }
}
