//! Multi-GPU regression gate (#1125/#1126): CUDA's current device is per host
//! thread, so a worker thread that never ran `CudaState::try_new` must still be
//! bound to the selected ordinal before it touches the device.
//!
//! On a single-GPU host this passes trivially (the selected ordinal is 0, the
//! default). On a multi-GPU host where auto-select chooses a non-zero ordinal
//! (e.g. the A2000 box: CUDA ordinal 0 is the 2080 Ti, ordinal 1 the A2000),
//! the fresh-thread checks below are the difference between a valid stream and
//! `cudaErrorInvalidResourceHandle` / `cudaErrorIllegalAddress`.
use super::*;

extern "C" {
    fn cudaGetDevice(device: *mut i32) -> i32;
}

fn current_device() -> i32 {
    let mut d = -1;
    let rc = unsafe { cudaGetDevice(&mut d) };
    assert_eq!(rc, 0, "cudaGetDevice failed with {rc}");
    d
}

#[test]
fn cuda_worker_threads_bind_the_selected_device() {
    CudaState::init();
    let Some(state) = CudaState::get() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let selected = state.device_ordinal();
    // A stream created on the init thread (its context carries the selected
    // ordinal) is the one a CudaBackend would hand to later worker threads.
    let stream = state.create_stream();
    if stream.is_null() {
        eprintln!("skipping: device gave no backend stream");
        return;
    }

    // A fresh host thread starts at CUDA device 0, whatever was selected.
    // On a multi-GPU host this is the pre-fix failure: `selected != 0`, yet the
    // worker thread's runtime calls would land on device 0.
    let default = std::thread::spawn(current_device).join().unwrap();
    assert_eq!(default, 0, "a fresh host thread defaults to CUDA device 0");

    // `CudaState::get()` must rebind the selected device on this thread, and
    // the static allocation path must keep it bound.
    let (after_get, after_malloc) = std::thread::spawn(|| {
        let st = CudaState::get().expect("state initialized before this thread");
        let after_get = current_device();
        let ptr = CudaState::cuda_malloc(4);
        assert!(!ptr.is_null(), "cudaMalloc after thread binding failed");
        let after_malloc = current_device();
        CudaState::cuda_free(ptr);
        (after_get, after_malloc)
    })
    .join()
    .unwrap();
    assert_eq!(
        after_get, selected,
        "CudaState::get() must bind the selected CUDA device on a new thread"
    );
    assert_eq!(
        after_malloc, selected,
        "cuda_malloc must keep the selected CUDA device bound"
    );

    // The backend's bind path (`CudaBackend::bind` -> `bind_stream`) must also
    // bind the device, not just the stream: on multi-GPU hosts the stream
    // belongs to the selected device's context while the new thread defaults to
    // device 0.
    let stream_addr = stream as usize;
    let after_bind = std::thread::spawn(move || {
        let _bound = bind_stream(stream_addr as *mut std::ffi::c_void);
        current_device()
    })
    .join()
    .unwrap();
    assert_eq!(
        after_bind, selected,
        "bind_stream must bind the selected CUDA device on a new thread"
    );

    state.destroy_stream(stream);
}
