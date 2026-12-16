//! `#[cfg(test)] mod tests` for the CUDA method families.
//!
//! #1002: the q8_0 panel-A producer fusion is a two-part contract — the fused
//! producers must emit the same `(qa8, sda)` plane as the standalone prepass,
//! and the host wrapper must record that plane in the `MmqCache` under the key
//! the panel GEMM consults. Both halves are direct device tests so a change to
//! the swizzle, the KDR tiling or the cache key fails here, not as a silent
//! prefill regression.

use super::*;

fn device() -> Option<&'static CudaState> {
    CudaState::init();
    CudaState::get()
}

fn gen_acts(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f64) / ((1u64 << 31) as f64) - 1.0;
            let mag = if (s >> 60) & 7 == 0 { 1e-5 } else { 3.0 };
            (u as f32) * mag
        })
        .collect()
}

fn upload_f32(ptr: *mut std::ffi::c_void, data: &[f32]) {
    let err = unsafe {
        cudaMemcpy(
            ptr,
            data.as_ptr() as *const std::ffi::c_void,
            data.len() * 4,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    };
    assert_eq!(err, 0, "H2D failed: {err}");
}

fn upload_bytes(ptr: *mut std::ffi::c_void, data: &[u8]) {
    let err = unsafe {
        cudaMemcpy(
            ptr,
            data.as_ptr() as *const std::ffi::c_void,
            data.len(),
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    };
    assert_eq!(err, 0, "H2D failed: {err}");
}

fn download_bytes(ptr: *mut std::ffi::c_void, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    let err = unsafe {
        cudaMemcpy(
            out.as_mut_ptr() as *mut std::ffi::c_void,
            ptr as *const std::ffi::c_void,
            n,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        )
    };
    assert_eq!(err, 0, "D2H failed: {err}");
    out
}

fn download_f32(ptr: *mut std::ffi::c_void, n: usize) -> Vec<f32> {
    let bytes = download_bytes(ptr, n * 4);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a
        .iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
    {
        panic!(
            "{what}: first difference at {i}: {:#010x} vs {:#010x} ({a_i} vs {b_i})",
            a[i].to_bits(),
            b[i].to_bits(),
            a_i = a[i],
            b_i = b[i]
        );
    }
}

fn assert_bytes_eq(a: &[u8], b: &[u8], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!(
            "{what}: first difference at {i}: {:#04x} vs {:#04x}",
            a[i], b[i]
        );
    }
}

/// #1002: both fused q8_0 producers must write the standalone prepass's plane
/// byte-for-byte (and the f32 producer output bit-for-bit). Tested at KDR 4
/// and 8, with a partial 128-token tail so the padded rows are compared too.
#[test]
fn q80_swz_fused_producers_match_the_standalone_prepass() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let (d, n) = (512usize, 131usize);
    let eps = 1e-6f32;
    let x = gen_acts(n * d, 0x1234_5678);
    let w = gen_acts(d, 0x9abc_def0);
    let gate = gen_acts(n * d, 0x0f0f_1234);
    let up = gen_acts(n * d, 0x5678_9abc);

    let dx = CudaState::cuda_malloc(n * d * 4);
    let dw = CudaState::cuda_malloc(d * 4);
    let dy_plain = CudaState::cuda_malloc(n * d * 4);
    let dy_fused = CudaState::cuda_malloc(n * d * 4);
    let dgate = CudaState::cuda_malloc(n * d * 4);
    let dup = CudaState::cuda_malloc(n * d * 4);
    let dsw_plain = CudaState::cuda_malloc(n * d * 4);
    let dsw_fused = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dx, &x);
    upload_f32(dw, &w);
    upload_f32(dgate, &gate);
    upload_f32(dup, &up);

    for kdr in [4i32, 8] {
        let ntb = n.div_ceil(128);
        let nchunk = d / 32;
        let nktile = nchunk.div_ceil(kdr as usize);
        let qbytes = ntb * nktile * (kdr as usize) * 128 * 32;
        let sbytes = ntb * nktile * (kdr as usize) * 128 * 8;
        let q_plain = CudaState::cuda_malloc(qbytes);
        let s_plain = CudaState::cuda_malloc(sbytes);
        let q_fused = CudaState::cuda_malloc(qbytes);
        let s_fused = CudaState::cuda_malloc(sbytes);
        let q_plain_sw = CudaState::cuda_malloc(qbytes);
        let s_plain_sw = CudaState::cuda_malloc(sbytes);
        let q_fused_sw = CudaState::cuda_malloc(qbytes);
        let s_fused_sw = CudaState::cuda_malloc(sbytes);
        let stc = st.stream();
        unsafe {
            // RMSNorm: plain producer -> standalone prepass vs fused producer.
            st.rms_norm(dx, Some(dw), dy_plain, d, n, eps);
            launch_quantize_q8_0_a_swz(
                dy_plain as *const f32,
                q_plain as *mut u8,
                s_plain as *mut u32,
                d as i32,
                n as i32,
                ntb as i32,
                nktile as i32,
                kdr,
                stc,
            );
            launch_rms_norm_quant_swz(
                dx as *const f32,
                dw as *const f32,
                dy_fused as *mut f32,
                q_fused as *mut u8,
                s_fused as *mut u32,
                d as i32,
                eps,
                n as i32,
                nktile as i32,
                kdr,
                stc,
            );
            // SwiGLU: the same two arms.
            st.swiglu_f32(dgate, dup, dsw_plain, n * d);
            launch_quantize_q8_0_a_swz(
                dsw_plain as *const f32,
                q_plain_sw as *mut u8,
                s_plain_sw as *mut u32,
                d as i32,
                n as i32,
                ntb as i32,
                nktile as i32,
                kdr,
                stc,
            );
            launch_swiglu_quant_swz(
                dgate as *const f32,
                dup as *const f32,
                dsw_fused as *mut f32,
                q_fused_sw as *mut u8,
                s_fused_sw as *mut u32,
                d as i32,
                n as i32,
                nktile as i32,
                kdr,
                stc,
            );
        }
        st.sync();

        assert_bits_eq(
            &download_f32(dy_plain, n * d),
            &download_f32(dy_fused, n * d),
            &format!("RMSNorm f32 (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(q_plain, qbytes),
            &download_bytes(q_fused, qbytes),
            &format!("RMSNorm qs plane (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(s_plain, sbytes),
            &download_bytes(s_fused, sbytes),
            &format!("RMSNorm sda plane (kdr={kdr})"),
        );
        assert_bits_eq(
            &download_f32(dsw_plain, n * d),
            &download_f32(dsw_fused, n * d),
            &format!("SwiGLU f32 (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(q_plain_sw, qbytes),
            &download_bytes(q_fused_sw, qbytes),
            &format!("SwiGLU qs plane (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(s_plain_sw, sbytes),
            &download_bytes(s_fused_sw, sbytes),
            &format!("SwiGLU sda plane (kdr={kdr})"),
        );
        for p in [
            q_plain, s_plain, q_fused, s_fused, q_plain_sw, s_plain_sw, q_fused_sw, s_fused_sw,
        ] {
            CudaState::cuda_free(p);
        }
    }
    for p in [dx, dw, dy_plain, dy_fused, dgate, dup, dsw_plain, dsw_fused] {
        CudaState::cuda_free(p);
    }
}

/// #1002: the host wrappers record the panel plane under the consumer's key,
/// and the panel GEMM's `mmq_quantize_a_swz` hits that entry (a cache hit must
/// not launch the standalone prepass — proven with a sentinel pattern placed
/// in the plane after the producer ran).
#[test]
fn q80_swz_fused_producers_record_the_panel_cache() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let (d, n) = (512usize, 131usize);
    let eps = 1e-6f32;
    let kdr = if st.mmq_kd <= 4 { 4usize } else { 8 };
    let ntb = n.div_ceil(128);
    let nchunk = d / 32;
    let nktile = nchunk.div_ceil(kdr);
    let x = gen_acts(n * d, 0x1111_2222);
    let w = gen_acts(d, 0x3333_4444);
    let dx = CudaState::cuda_malloc(n * d * 4);
    let dw = CudaState::cuda_malloc(d * 4);
    let dy = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dx, &x);
    upload_f32(dw, &w);

    st.clear_mmq_cache();
    st.rms_norm_quant_swz(dx, dw, dy, d, n, eps)
        .expect("rms_norm_quant_swz");
    st.sync();
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("rms producer records a cache entry");
        assert!(c.active && c.qa_swz && !c.transposed && !c.dead_write);
        assert_eq!(c.key, (dy as usize, n, d));
        assert_eq!(c.key_swz, (dy as usize, d, n, kdr));
        assert_eq!(c.a_swz_key, (ntb, nktile));
        assert_eq!(c.q8, 0);
        assert_ne!(c.qa8, 0);
        assert_ne!(c.sda, 0);
    }
    let (qptr, qsize) = st.buf_qa8_t.slot();
    assert!(qsize > 0);
    let sentinel = vec![0x5Au8; 16];
    upload_bytes(qptr.0, &sentinel);
    st.sync();
    let hit = unsafe {
        st.mmq_quantize_a_swz(
            dy as *const f32,
            d as i32,
            n as i32,
            st.stream(),
            kdr as i32,
        )
    };
    assert_eq!(hit.0, qptr.0 as usize);
    st.sync();
    assert_bytes_eq(
        &download_bytes(qptr.0, 16),
        &sentinel,
        "panel prepass must not have run on the producer's cache hit",
    );

    let gate = gen_acts(n * d, 0x5555_6666);
    let up = gen_acts(n * d, 0x7777_8888);
    let dgate = CudaState::cuda_malloc(n * d * 4);
    let dup = CudaState::cuda_malloc(n * d * 4);
    let dsw = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dgate, &gate);
    upload_f32(dup, &up);
    st.clear_mmq_cache();
    st.swiglu_quant_swz(dgate, dup, dsw, d, n)
        .expect("swiglu_quant_swz");
    st.sync();
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("swiglu producer records a cache entry");
        assert!(c.active && c.qa_swz && !c.transposed && !c.dead_write);
        assert_eq!(c.key, (dsw as usize, n, d));
        assert_eq!(c.key_swz, (dsw as usize, d, n, kdr));
        assert_eq!(c.a_swz_key, (ntb, nktile));
    }
    let (qptr, _) = st.buf_qa8_t.slot();
    upload_bytes(qptr.0, &sentinel);
    st.sync();
    let hit = unsafe {
        st.mmq_quantize_a_swz(
            dsw as *const f32,
            d as i32,
            n as i32,
            st.stream(),
            kdr as i32,
        )
    };
    assert_eq!(hit.0, qptr.0 as usize);
    st.sync();
    assert_bytes_eq(
        &download_bytes(qptr.0, 16),
        &sentinel,
        "panel prepass must not have run on the swiglu producer's cache hit",
    );
    st.clear_mmq_cache();
    for p in [dx, dw, dy, dgate, dup, dsw] {
        CudaState::cuda_free(p);
    }
}
