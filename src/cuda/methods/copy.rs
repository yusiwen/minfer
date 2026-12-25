// host<->device copies (pre-split `src/cuda.rs`).
//
// Moved verbatim by the #262 layout split; declared by `src/cuda/methods.rs`,
// so `use super::*` reaches the CUDA runtime declarations and the helpers.

use super::*;

impl CudaState {
    // ─── Copy helpers ─────────────────────────────────────────

    pub fn copy_to_device(&self, src: &[u8], dst: *mut std::ffi::c_void) {
        self.ensure_device();
        unsafe {
            cudaMemcpy(
                dst,
                src.as_ptr() as *const std::ffi::c_void,
                src.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            );
        }
    }

    /// 7e⑥ + #1040: async H2D input fill through the pinned staging ring.
    /// The data is copied into pinned host memory (cheap, CPU-side), then
    /// `cudaMemcpyAsync` queues the transfer on the stream — the call returns
    /// before the copy lands; same-stream ordering guarantees the fill completes
    /// before the kernels that read the buffer.
    ///
    /// An input larger than one 2 MiB slot is chunked through the ring rather
    /// than falling back to a blocking `cudaMemcpy` on the legacy default
    /// stream: that stream is not ordered with the backend's non-blocking
    /// stream, so a GPU split could read a partially written hidden state
    /// (#1040). The ring wrap sync stays the only host block in this path. If
    /// pinned allocation failed entirely, the fill is still issued with a
    /// stream-ordered `cudaMemcpyAsync` (pageable host memory), never the
    /// legacy-default-stream blocking copy.
    pub fn write_input_async(&self, data: &[u8], dst: *mut std::ffi::c_void) {
        const STAGING_SLOTS: usize = 8;
        const STAGING_SLOT_BYTES: usize = 2 * 1024 * 1024;
        if data.is_empty() {
            return;
        }
        self.ensure_device();
        // #188: the ring is keyed on the bound stream — its slots are the
        // source of a `cudaMemcpyAsync` on that stream, so two engines must not
        // share one.
        let key = current_stream_key();
        let mut map = self.staging.lock().unwrap();
        if !map.contains_key(&key) {
            let mut ptrs = Vec::new();
            let mut alloc_err = 0i32;
            for _ in 0..STAGING_SLOTS {
                let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
                alloc_err = unsafe { cudaHostAlloc(&mut p, STAGING_SLOT_BYTES, 0) };
                if alloc_err != 0 {
                    break;
                }
                ptrs.push(p as *mut u8);
            }
            // a shrunken ring silently degrades to a stream sync every
            // `ptrs.len()` fills — surface it (Phase 8 review)
            if ptrs.len() != STAGING_SLOTS {
                eprintln!(
                    "CUDA: pinned staging ring shrunk to {}/{} slots (cudaHostAlloc err {});                      a full ring syncs before reuse",
                    ptrs.len(),
                    STAGING_SLOTS,
                    alloc_err
                );
            }
            if !ptrs.is_empty() {
                map.insert(
                    key,
                    PinnedPool {
                        ptrs,
                        slot_bytes: STAGING_SLOT_BYTES,
                        next: 0,
                    },
                );
            }
        }
        // No pinned slot at all (cudaHostAlloc failed): keep the copy ordered
        // on the bound stream. A pageable `cudaMemcpyAsync` is staged by the
        // runtime before it returns, so the source slice is safe to drop.
        if map.get(&key).map_or(true, |p| p.ptrs.is_empty()) {
            drop(map);
            unsafe {
                cudaMemcpyAsync(
                    dst,
                    data.as_ptr() as *const std::ffi::c_void,
                    data.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream(),
                );
            }
            return;
        }
        let stream = self.stream();
        let mut offset = 0usize;
        while offset < data.len() {
            // ring wrap: retire all in-flight copies before reusing slot 0. The
            // reset is re-checked under the re-lock so two threads that both
            // observed the full ring cannot both take slot 0 (Phase 8 review).
            if map.get(&key).is_some_and(|p| p.next >= p.ptrs.len()) {
                drop(map);
                self.sync();
                map = self.staging.lock().unwrap();
                if let Some(pool) = map.get_mut(&key) {
                    pool.next = 0;
                }
            }
            let (slot, slot_bytes) = {
                let pool = map.get_mut(&key).expect("the ring exists (checked above)");
                if pool.next >= pool.ptrs.len() {
                    pool.next = 0;
                }
                let p = pool.ptrs[pool.next];
                pool.next += 1;
                (p, pool.slot_bytes)
            };
            let chunk = (data.len() - offset).min(slot_bytes);
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().add(offset), slot, chunk);
                cudaMemcpyAsync(
                    (dst as *mut u8).add(offset) as *mut std::ffi::c_void,
                    slot as *const std::ffi::c_void,
                    chunk,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                );
            }
            offset += chunk;
        }
    }

    pub fn copy_from_device(&self, src: *const std::ffi::c_void, dst: &mut [u8]) {
        self.ensure_device();
        unsafe {
            cudaMemcpy(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                src,
                dst.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            );
        }
    }

    /// R3-A2: D2H read through our own pinned staging buffer. The caller has
    /// already synchronized the stream; the copy is a blocking `cudaMemcpy`
    /// whose DESTINATION is pinned — no driver-internal bounce buffer, no
    /// pageable staging — followed by a plain CPU copy out to the caller's
    /// (pageable) slice. `MINFER_NO_PINNED_READBACK=1` or a cudaHostAlloc
    /// failure falls back to the pageable path (`copy_from_device`).
    pub fn copy_from_device_pinned(&self, src: *const std::ffi::c_void, dst: &mut [u8]) {
        static FALLBACK_WARNED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        self.ensure_device();
        if crate::config::get().no_pinned_readback {
            self.copy_from_device(src, dst);
            return;
        }
        // headroom so small size changes don't churn the allocation
        let need = dst.len().max(4 * 1024 * 1024);
        let mut guard = self.readback.lock().unwrap();
        if guard.as_ref().map_or(true, |b| b.bytes < need) {
            if let Some(old) = guard.take() {
                drop(old); // cudaFreeHost
            }
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let err = unsafe { cudaHostAlloc(&mut p, need, 0) };
            if err != 0 {
                drop(guard);
                if !FALLBACK_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "CUDA: pinned readback alloc failed (err {err}); pageable D2H fallback"
                    );
                }
                self.copy_from_device(src, dst);
                return;
            }
            *guard = Some(PinnedBuf {
                ptr: p as *mut u8,
                bytes: need,
            });
        }
        let buf = guard.as_mut().unwrap();
        unsafe {
            cudaMemcpy(
                buf.ptr as *mut std::ffi::c_void,
                src,
                dst.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            );
            std::ptr::copy_nonoverlapping(buf.ptr, dst.as_mut_ptr(), dst.len());
        }
    }

    pub fn copy_device_to_device(
        &self,
        src: *const std::ffi::c_void,
        dst: *mut std::ffi::c_void,
        size: usize,
    ) {
        unsafe {
            // Stream-ordered (not the legacy-sync cudaMemcpy): capturable
            // inside a CUDA Graph capture window and race-free with replay.
            cudaMemcpyAsync(
                dst as *mut std::ffi::c_void,
                src,
                size,
                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                self.stream(),
            );
        }
    }
}
