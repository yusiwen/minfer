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

fn upload_i32(ptr: *mut std::ffi::c_void, data: &[i32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(ptr, &bytes);
}

fn f16_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
    }
    out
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
/// #1006: the skip-write kernels must emit the same planes while leaving their
/// f32 output buffer at a bit-pattern sentinel.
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
    let dy_skip = CudaState::cuda_malloc(n * d * 4);
    let dsw_skip = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dx, &x);
    upload_f32(dw, &w);
    upload_f32(dgate, &gate);
    upload_f32(dup, &up);
    let f32_sentinel = vec![f32::from_bits(0x5A5A_5A5A); n * d];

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
        let q_skip = CudaState::cuda_malloc(qbytes);
        let s_skip = CudaState::cuda_malloc(sbytes);
        let q_skip_sw = CudaState::cuda_malloc(qbytes);
        let s_skip_sw = CudaState::cuda_malloc(sbytes);
        // The sda layout has unwritten padding words (the panel reader only
        // consumes the indexed words). Both kernels leave that padding alone,
        // so allocator reuse can make a whole-buffer comparison differ; zero
        // both arms before the launches.
        let zero_plane = vec![0u8; sbytes];
        for p in [s_plain, s_fused, s_plain_sw, s_fused_sw, s_skip, s_skip_sw] {
            upload_bytes(p, &zero_plane);
        }
        upload_f32(dy_skip, &f32_sentinel);
        upload_f32(dsw_skip, &f32_sentinel);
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
            // #1006: skip-write arms.
            launch_rms_norm_quant_swz_nw(
                dx as *const f32,
                dw as *const f32,
                q_skip as *mut u8,
                s_skip as *mut u32,
                d as i32,
                eps,
                n as i32,
                nktile as i32,
                kdr,
                stc,
            );
            launch_swiglu_quant_swz_nw(
                dgate as *const f32,
                dup as *const f32,
                q_skip_sw as *mut u8,
                s_skip_sw as *mut u32,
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
        assert_bits_eq(
            &download_f32(dy_skip, n * d),
            &f32_sentinel,
            &format!("RMSNorm skip f32 sentinel (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(q_skip, qbytes),
            &download_bytes(q_plain, qbytes),
            &format!("RMSNorm skip qs plane (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(s_skip, sbytes),
            &download_bytes(s_plain, sbytes),
            &format!("RMSNorm skip sda plane (kdr={kdr})"),
        );
        assert_bits_eq(
            &download_f32(dsw_skip, n * d),
            &f32_sentinel,
            &format!("SwiGLU skip f32 sentinel (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(q_skip_sw, qbytes),
            &download_bytes(q_plain_sw, qbytes),
            &format!("SwiGLU skip qs plane (kdr={kdr})"),
        );
        assert_bytes_eq(
            &download_bytes(s_skip_sw, sbytes),
            &download_bytes(s_plain_sw, sbytes),
            &format!("SwiGLU skip sda plane (kdr={kdr})"),
        );
        for p in [
            q_plain, s_plain, q_fused, s_fused, q_plain_sw, s_plain_sw, q_fused_sw, s_fused_sw,
            q_skip, s_skip, q_skip_sw, s_skip_sw,
        ] {
            CudaState::cuda_free(p);
        }
    }
    for p in [
        dx, dw, dy_plain, dy_fused, dy_skip, dgate, dup, dsw_plain, dsw_fused, dsw_skip,
    ] {
        CudaState::cuda_free(p);
    }
}

/// #1090: the dual-plane RMSNorm producer must emit BOTH standalone prepass
/// images byte-for-byte (pad40_t for q/k, panel swz for v) and the same f32
/// output, while the skip-f32 variant leaves its f32 buffer untouched. Shapes
/// cover the 0.5B 896 tail (28 chunks padded to 32 in pad40; swz padded chunks
/// at KDR 8), 640 (pad40 pad beyond the swz chunk count), whole-256 512, and
/// partial 128/64-token tiles so every padded row and chunk is compared.
#[test]
fn dual_plane_rms_norm_producer_matches_both_standalone_prepasses() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let eps = 1e-6f32;
    let shapes = [(896usize, 130usize), (896, 17), (640, 65), (512, 131)];
    let guard = 4096usize;
    for (d, n) in shapes {
        let x = gen_acts(n * d, 0x1090_0001 ^ ((d as u64) << 16) ^ n as u64);
        let w = gen_acts(d, 0x1090_0002 ^ d as u64);
        let dx = CudaState::cuda_malloc(n * d * 4);
        let dw = CudaState::cuda_malloc(d * 4);
        let dy_plain = CudaState::cuda_malloc(n * d * 4);
        let dy_fused = CudaState::cuda_malloc(n * d * 4);
        let dy_skip = CudaState::cuda_malloc(n * d * 4);
        upload_f32(dx, &x);
        upload_f32(dw, &w);
        let f32_sentinel = vec![f32::from_bits(0x5A5A_5A5A); n * d];

        for kdr in [4i32, 8] {
            let nchunk = d / 32;
            let nchunk_pad = (nchunk + 7) & !7;
            let ntb64 = n.div_ceil(64);
            let ntb128 = n.div_ceil(128);
            let nktile = nchunk.div_ceil(kdr as usize);
            let pad_qbytes = ntb64 * nchunk_pad * 2048;
            let pad_sbytes = ntb64 * nchunk_pad * 256;
            let swz_qbytes = ntb128 * nktile * (kdr as usize) * 128 * 32;
            let swz_sbytes = ntb128 * nktile * (kdr as usize) * 128 * 8;

            let pad_q_ref = CudaState::cuda_malloc(pad_qbytes + guard);
            let pad_s_ref = CudaState::cuda_malloc(pad_sbytes + guard);
            let swz_q_ref = CudaState::cuda_malloc(swz_qbytes + guard);
            let swz_s_ref = CudaState::cuda_malloc(swz_sbytes + guard);
            let pad_q_fused = CudaState::cuda_malloc(pad_qbytes + guard);
            let pad_s_fused = CudaState::cuda_malloc(pad_sbytes + guard);
            let swz_q_fused = CudaState::cuda_malloc(swz_qbytes + guard);
            let swz_s_fused = CudaState::cuda_malloc(swz_sbytes + guard);
            let pad_q_skip = CudaState::cuda_malloc(pad_qbytes + guard);
            let pad_s_skip = CudaState::cuda_malloc(pad_sbytes + guard);
            let swz_q_skip = CudaState::cuda_malloc(swz_qbytes + guard);
            let swz_s_skip = CudaState::cuda_malloc(swz_sbytes + guard);

            // q planes: sentinel guard after the exact plane; sda planes: zero
            // the used image (the sda layout has unwritten padding words that
            // both arms leave alone) and sentinel the guard.
            let q_init = vec![0xA5u8; pad_qbytes + guard];
            let sq_init = vec![0xA5u8; swz_qbytes + guard];
            let pad_s_init = {
                let mut v = vec![0u8; pad_sbytes + guard];
                v[pad_sbytes..].fill(0xA5);
                v
            };
            let swz_s_init = {
                let mut v = vec![0u8; swz_sbytes + guard];
                v[swz_sbytes..].fill(0xA5);
                v
            };
            for p in [pad_q_ref, pad_q_fused, pad_q_skip] {
                upload_bytes(p, &q_init);
            }
            for p in [swz_q_ref, swz_q_fused, swz_q_skip] {
                upload_bytes(p, &sq_init);
            }
            for p in [pad_s_ref, pad_s_fused, pad_s_skip] {
                upload_bytes(p, &pad_s_init);
            }
            for p in [swz_s_ref, swz_s_fused, swz_s_skip] {
                upload_bytes(p, &swz_s_init);
            }
            upload_f32(dy_skip, &f32_sentinel);
            let stream = st.stream();
            unsafe {
                // Reference: plain RMSNorm -> standalone pad40_t + swz prepasses.
                st.rms_norm(dx, Some(dw), dy_plain, d, n, eps);
                launch_quantize_q8_0_pad40_t(
                    dy_plain as *const f32,
                    pad_q_ref as *mut u8,
                    pad_s_ref as *mut u8,
                    d as i32,
                    n as i32,
                    nchunk as i32,
                    ntb64 as i32,
                    stream,
                );
                launch_quantize_q8_0_a_swz(
                    dy_plain as *const f32,
                    swz_q_ref as *mut u8,
                    swz_s_ref as *mut u32,
                    d as i32,
                    n as i32,
                    ntb128 as i32,
                    nktile as i32,
                    kdr,
                    stream,
                );
                // Mode 1: both planes + f32.
                launch_rms_norm_quant_dual_f32_t(
                    dx as *const f32,
                    dw as *const f32,
                    dy_fused as *mut f32,
                    pad_q_fused as *mut u8,
                    pad_s_fused as *mut u8,
                    swz_q_fused as *mut u8,
                    swz_s_fused as *mut u32,
                    d as i32,
                    eps,
                    n as i32,
                    nchunk as i32,
                    nchunk_pad as i32,
                    ntb64 as i32,
                    nktile as i32,
                    kdr,
                    stream,
                );
                // Mode 2: both planes, f32 untouched.
                launch_rms_norm_quant_dual_nw_f32_t(
                    dx as *const f32,
                    dw as *const f32,
                    dy_skip as *mut f32,
                    pad_q_skip as *mut u8,
                    pad_s_skip as *mut u8,
                    swz_q_skip as *mut u8,
                    swz_s_skip as *mut u32,
                    d as i32,
                    eps,
                    n as i32,
                    nchunk as i32,
                    nchunk_pad as i32,
                    ntb64 as i32,
                    nktile as i32,
                    kdr,
                    stream,
                );
            }
            st.sync();
            let tag = format!("d={d} n={n} kdr={kdr}");
            assert_bits_eq(
                &download_f32(dy_fused, n * d),
                &download_f32(dy_plain, n * d),
                &format!("{tag}: dual f32 output"),
            );
            assert_bits_eq(
                &download_f32(dy_skip, n * d),
                &f32_sentinel,
                &format!("{tag}: skip-f32 sentinel"),
            );
            for (label, fused, skip, reference, bytes) in [
                (
                    "pad40 qs",
                    pad_q_fused,
                    pad_q_skip,
                    pad_q_ref,
                    pad_qbytes + guard,
                ),
                (
                    "pad40 sda",
                    pad_s_fused,
                    pad_s_skip,
                    pad_s_ref,
                    pad_sbytes + guard,
                ),
                (
                    "swz qs",
                    swz_q_fused,
                    swz_q_skip,
                    swz_q_ref,
                    swz_qbytes + guard,
                ),
                (
                    "swz sda",
                    swz_s_fused,
                    swz_s_skip,
                    swz_s_ref,
                    swz_sbytes + guard,
                ),
            ] {
                let want = download_bytes(reference, bytes);
                assert_bytes_eq(
                    &download_bytes(fused, bytes),
                    &want,
                    &format!("{tag}: mode-1 {label}"),
                );
                assert_bytes_eq(
                    &download_bytes(skip, bytes),
                    &want,
                    &format!("{tag}: mode-2 {label}"),
                );
            }
            for p in [
                pad_q_ref,
                pad_s_ref,
                swz_q_ref,
                swz_s_ref,
                pad_q_fused,
                pad_s_fused,
                swz_q_fused,
                swz_s_fused,
                pad_q_skip,
                pad_s_skip,
                swz_q_skip,
                swz_s_skip,
            ] {
                CudaState::cuda_free(p);
            }
        }
        for p in [dx, dw, dy_plain, dy_fused, dy_skip] {
            CudaState::cuda_free(p);
        }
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

/// #1090: one dual producer pass records BOTH cache entries (transposed
/// pad40_t and panel swz) under `y`; q/k and v hits read their own planes and
/// do not overwrite a sentinel; the mode-2 variant records `dead_write`, leaves
/// the f32 buffer untouched, serves both hits, and refuses a miss loudly.
#[test]
fn dual_producer_records_both_cache_entries_and_serves_both_paths() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let (d, n) = (896usize, 130usize);
    let eps = 1e-6f32;
    let kdr = if st.mmq_kd <= 4 { 4usize } else { 8 };
    let nchunk = d / 32;
    let ntb64 = n.div_ceil(64);
    let ntb128 = n.div_ceil(128);
    let nktile = nchunk.div_ceil(kdr);
    let x = gen_acts(n * d, 0x1090_1001);
    let w = gen_acts(d, 0x1090_1002);
    let dx = CudaState::cuda_malloc(n * d * 4);
    let dw = CudaState::cuda_malloc(d * 4);
    let dy = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dx, &x);
    upload_f32(dw, &w);

    let read_entry = || {
        let map = st.mmq_cache.lock().unwrap();
        *map.get(&current_stream_key())
            .expect("dual producer must record a cache entry")
    };

    st.clear_mmq_cache();
    st.rms_norm_quant_dual(dx, dw, dy, d, n, eps)
        .expect("rms_norm_quant_dual");
    st.sync();
    let c = read_entry();
    assert!(c.active && c.transposed && c.qa_swz && c.swz_dedicated && !c.dead_write);
    assert_eq!(c.key, (dy as usize, n, d));
    assert_eq!(c.key_swz, (dy as usize, d, n, kdr));
    assert_eq!(c.a_swz_key, (ntb128, nktile));
    assert_ne!(c.qa8, 0);
    assert_ne!(c.sda, 0);
    assert_ne!(c.swz_qa8, 0);
    assert_ne!(c.swz_sda, 0);
    assert_ne!(
        c.qa8, c.swz_qa8,
        "dual planes live in distinct scratch buffers"
    );
    let (pad_q, pad_s, swz_q, swz_s) = (c.qa8, c.sda, c.swz_qa8, c.swz_sda);
    assert_eq!(
        unsafe {
            st.mmq_quantize_transposed(
                dy as *const f32,
                d as i32,
                n as i32,
                nchunk as i32,
                ntb64 as i32,
                st.stream(),
            )
        },
        (pad_q, pad_s),
        "legacy q/k must hit the transposed pad40 plane"
    );
    assert_eq!(
        unsafe {
            st.mmq_quantize_a_swz(
                dy as *const f32,
                d as i32,
                n as i32,
                st.stream(),
                kdr as i32,
            )
        },
        (swz_q, swz_s),
        "Q8_0 v must hit the dedicated swz plane"
    );
    let sentinel = vec![0x5Au8; 16];
    upload_bytes(swz_q as *mut std::ffi::c_void, &sentinel);
    st.sync();
    let hit_s = unsafe {
        st.mmq_quantize_a_swz(
            dy as *const f32,
            d as i32,
            n as i32,
            st.stream(),
            kdr as i32,
        )
    };
    assert_eq!(hit_s, (swz_q, swz_s));
    st.sync();
    assert_bytes_eq(
        &download_bytes(swz_q as *mut std::ffi::c_void, 16),
        &sentinel,
        "dual swz hit must not overwrite the recorded plane",
    );

    // Mode 2: f32 untouched, both hits still served, misses refuse.
    let f32_sentinel = vec![f32::from_bits(0x5A5A_5A5A); n * d];
    upload_f32(dy, &f32_sentinel);
    st.clear_mmq_cache();
    st.rms_norm_quant_dual_nw(dx, dw, dy, d, n, eps)
        .expect("rms_norm_quant_dual_nw");
    st.sync();
    let c = read_entry();
    assert!(c.active && c.transposed && c.qa_swz && c.swz_dedicated && c.dead_write);
    assert_eq!(c.key, (dy as usize, n, d));
    assert_eq!(c.key_swz, (dy as usize, d, n, kdr));
    assert_eq!(c.a_swz_key, (ntb128, nktile));
    assert_bits_eq(
        &download_f32(dy, n * d),
        &f32_sentinel,
        "mode-2 dual producer must not write f32",
    );
    assert_eq!(
        unsafe {
            st.mmq_quantize_transposed(
                dy as *const f32,
                d as i32,
                n as i32,
                nchunk as i32,
                ntb64 as i32,
                st.stream(),
            )
        },
        (c.qa8, c.sda),
        "mode-2 transposed hit"
    );
    assert_eq!(
        unsafe {
            st.mmq_quantize_a_swz(
                dy as *const f32,
                d as i32,
                n as i32,
                st.stream(),
                kdr as i32,
            )
        },
        (c.swz_qa8, c.swz_sda),
        "mode-2 swz hit"
    );
    let nt_miss = n + 1;
    assert_eq!(
        unsafe {
            st.mmq_quantize_transposed(
                dy as *const f32,
                d as i32,
                nt_miss as i32,
                nchunk as i32,
                nt_miss.div_ceil(64) as i32,
                st.stream(),
            )
        },
        (0, 0),
        "mode-2 transposed miss must refuse to re-read the dead f32 source"
    );
    assert_eq!(
        unsafe {
            st.mmq_quantize_a_swz(
                dy as *const f32,
                d as i32,
                nt_miss as i32,
                st.stream(),
                kdr as i32,
            )
        },
        (0, 0),
        "mode-2 swz miss must refuse to re-read the dead f32 source"
    );
    assert_eq!(
        unsafe {
            st.mmq_quantize_native(
                dy as *const f32,
                d as i32,
                n as i32,
                st.stream(),
                false,
                false,
            )
        },
        0,
        "mode-2 native fallback must refuse to re-read the dead f32 source"
    );
    st.clear_mmq_cache();
    for p in [dx, dw, dy] {
        CudaState::cuda_free(p);
    }
}

/// #1006: the skip-write host wrappers record `dead_write = true` for the
/// immediately following panel consumer while leaving the producer's f32
/// output buffer at its sentinel.
#[test]
fn q80_swz_skip_write_hosts_record_dead_write_and_leave_f32() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let (d, n) = (512usize, 131usize);
    let eps = 1e-6f32;
    let kdr = if st.mmq_kd <= 4 { 4usize } else { 8 };
    let ntb = n.div_ceil(128);
    let nktile = (d / 32).div_ceil(kdr);
    let x = gen_acts(n * d, 0x1006_1111);
    let w = gen_acts(d, 0x1006_2222);
    let gate = gen_acts(n * d, 0x1006_3333);
    let up = gen_acts(n * d, 0x1006_4444);
    let dx = CudaState::cuda_malloc(n * d * 4);
    let dw = CudaState::cuda_malloc(d * 4);
    let dy = CudaState::cuda_malloc(n * d * 4);
    let dgate = CudaState::cuda_malloc(n * d * 4);
    let dup = CudaState::cuda_malloc(n * d * 4);
    let dsw = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dx, &x);
    upload_f32(dw, &w);
    upload_f32(dgate, &gate);
    upload_f32(dup, &up);
    let sentinel = vec![f32::from_bits(0x5A5A_5A5A); n * d];
    upload_f32(dy, &sentinel);
    upload_f32(dsw, &sentinel);

    st.clear_mmq_cache();
    st.rms_norm_quant_swz_nw(dx, dw, dy, d, n, eps)
        .expect("rms_norm_quant_swz_nw");
    st.sync();
    assert_bits_eq(
        &download_f32(dy, n * d),
        &sentinel,
        "RMSNorm skip host must leave f32 untouched",
    );
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("rms skip producer records a cache entry");
        assert!(c.active && c.qa_swz && !c.transposed && c.dead_write);
        assert_eq!(c.key, (dy as usize, n, d));
        assert_eq!(c.key_swz, (dy as usize, d, n, kdr));
        assert_eq!(c.a_swz_key, (ntb, nktile));
    }
    // The immediately following panel consumer must still hit the entry (the
    // dead-write guard is only for a MISS, not for the intended window).
    let hit = unsafe {
        st.mmq_quantize_a_swz(
            dy as *const f32,
            d as i32,
            n as i32,
            st.stream(),
            kdr as i32,
        )
    };
    assert_ne!(
        (hit.0, hit.1),
        (0, 0),
        "the skip producer's cache entry must serve its panel consumer"
    );
    // #1006: the dead_write entry is the loud backstop. Every quantize path
    // must refuse a cache miss for the same dead f32 source, including the
    // transposed and native routes that no q8 panel consumer may reach.
    let other_kdr = if kdr == 4 { 8i32 } else { 4i32 };
    let (q_t, s_t) = unsafe {
        st.mmq_quantize_transposed(
            dy as *const f32,
            d as i32,
            n as i32,
            (d / 32) as i32,
            ntb as i32,
            st.stream(),
        )
    };
    assert_eq!((q_t, s_t), (0, 0), "transposed path must refuse a dead A");
    let q_n = unsafe {
        st.mmq_quantize_native(
            dy as *const f32,
            d as i32,
            n as i32,
            st.stream(),
            false,
            false,
        )
    };
    assert_eq!(q_n, 0, "native path must refuse a dead A");
    let (q_a, s_a) = unsafe {
        st.mmq_quantize_a_swz(dy as *const f32, d as i32, n as i32, st.stream(), other_kdr)
    };
    assert_eq!((q_a, s_a), (0, 0), "a_swz path must refuse a dead A");

    st.clear_mmq_cache();
    st.swiglu_quant_swz_nw(dgate, dup, dsw, d, n)
        .expect("swiglu_quant_swz_nw");
    st.sync();
    assert_bits_eq(
        &download_f32(dsw, n * d),
        &sentinel,
        "SwiGLU skip host must leave f32 untouched",
    );
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("swiglu skip producer records a cache entry");
        assert!(c.active && c.qa_swz && !c.transposed && c.dead_write);
        assert_eq!(c.key, (dsw as usize, n, d));
        assert_eq!(c.key_swz, (dsw as usize, d, n, kdr));
        assert_eq!(c.a_swz_key, (ntb, nktile));
    }
    st.clear_mmq_cache();
    for p in [dx, dw, dy, dgate, dup, dsw] {
        CudaState::cuda_free(p);
    }
}

/// #1013: the K-quant mode-2 host wrappers record a `dead_write` transposed
/// entry while leaving the producer's f32 output untouched; the intended
/// consumer hits the plane, and a cache miss on the same buffer refuses.
#[test]
fn kquant_skip_write_hosts_record_dead_write_and_leave_f32() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let (d, n) = (512usize, 128usize);
    let eps = 1e-6f32;
    let nchunk = (d / 32) as i32;
    let ntb = n.div_ceil(64) as i32;
    let x = gen_acts(n * d, 0x1013_1111);
    let w = gen_acts(d, 0x1013_2222);
    let gate = gen_acts(n * d, 0x1013_3333);
    let up = gen_acts(n * d, 0x1013_4444);
    let dx = CudaState::cuda_malloc(n * d * 4);
    let dw = CudaState::cuda_malloc(d * 4);
    let dy = CudaState::cuda_malloc(n * d * 4);
    let dgate = CudaState::cuda_malloc(n * d * 4);
    let dup = CudaState::cuda_malloc(n * d * 4);
    let dsw = CudaState::cuda_malloc(n * d * 4);
    upload_f32(dx, &x);
    upload_f32(dw, &w);
    upload_f32(dgate, &gate);
    upload_f32(dup, &up);
    let sentinel = vec![f32::from_bits(0x5A5A_5A5A); n * d];
    upload_f32(dy, &sentinel);
    upload_f32(dsw, &sentinel);

    st.clear_mmq_cache();
    st.rms_norm_quant_nw(dx, dw, dy, d, n, eps)
        .expect("rms_norm_quant_nw");
    st.sync();
    assert_bits_eq(
        &download_f32(dy, n * d),
        &sentinel,
        "K-quant RMSNorm skip host must leave f32 untouched",
    );
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("RMSNorm mode-2 host records a cache entry");
        assert!(c.active && c.transposed && c.dead_write);
        assert_eq!(c.key, (dy as usize, n, d));
    }
    // The intended consumer hits the recorded plane; a different key on the
    // same dead f32 source must refuse rather than re-read it.
    let hit = unsafe {
        st.mmq_quantize_transposed(
            dy as *const f32,
            d as i32,
            n as i32,
            nchunk,
            ntb,
            st.stream(),
        )
    };
    assert_ne!(
        (hit.0, hit.1),
        (0, 0),
        "the mode-2 producer's cache entry must serve its consumer"
    );
    let miss = unsafe {
        st.mmq_quantize_transposed(
            dy as *const f32,
            d as i32,
            (n + 1) as i32,
            nchunk,
            (n + 1).div_ceil(64) as i32,
            st.stream(),
        )
    };
    assert_eq!(miss, (0, 0), "a dead-write A miss must refuse");
    let native = unsafe {
        st.mmq_quantize_native(
            dy as *const f32,
            d as i32,
            n as i32,
            st.stream(),
            false,
            false,
        )
    };
    assert_eq!(native, 0, "the native path must refuse a dead A");

    st.clear_mmq_cache();
    st.swiglu_quant_nw(dgate, dup, dsw, d, n)
        .expect("swiglu_quant_nw");
    st.sync();
    assert_bits_eq(
        &download_f32(dsw, n * d),
        &sentinel,
        "K-quant SwiGLU skip host must leave f32 untouched",
    );
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("SwiGLU mode-2 host records a cache entry");
        assert!(c.active && c.transposed && c.dead_write);
        assert_eq!(c.key, (dsw as usize, n, d));
    }
    let hit = unsafe {
        st.mmq_quantize_transposed(
            dsw as *const f32,
            d as i32,
            n as i32,
            nchunk,
            ntb,
            st.stream(),
        )
    };
    assert_ne!((hit.0, hit.1), (0, 0));
    let miss = unsafe {
        st.mmq_quantize_transposed(
            dsw as *const f32,
            d as i32,
            (n + 1) as i32,
            nchunk,
            (n + 1).div_ceil(64) as i32,
            st.stream(),
        )
    };
    assert_eq!(miss, (0, 0), "a dead-write A miss must refuse");
    st.clear_mmq_cache();
    for p in [dx, dw, dy, dgate, dup, dsw] {
        CudaState::cuda_free(p);
    }
}

/// #1005 stage-1 probe: the fused attention epilogue must write both the same
/// f32 output and the standalone `quantize_q8_0_a_swz` plane. It runs the
/// production causal f16 FA path and the Q8OUT instantiation over identical
/// inputs for both head dims and both KDR choices, with one full and one tail
/// 128-token tile.
///
/// #1037: the hd-128 arm is gated on the queried
/// `cudaDevAttrMaxSharedMemoryPerBlockOptin` admitting the hd-128 FA need
/// (`FA_PREFILL_HD128_SMEM_NEED`, 87,040 B); the hd-64 arm fits the 48 KiB
/// default cap and runs on every device.
#[test]
fn q80_swz_attention_fused_kernel_matches_standalone() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let smem_limit = st.optin_smem_limit();
    let hd128_fa = smem_limit >= crate::cuda::FA_PREFILL_HD128_SMEM_NEED;
    let (nh, nk, nt, n_ctx) = (4usize, 2usize, 200usize, 256usize);
    let ntb = nt.div_ceil(128);
    let positions: Vec<i32> = (0..nt as i32).collect();
    for hd in [64usize, 128] {
        if hd == 128 && !hd128_fa {
            eprintln!(
                "skipping the hd-128 arm: the hd-128 FA prefill needs {} B of opt-in shared \
                 memory (`attention_prefill.cu`), but this device's queried \
                 cudaDevAttrMaxSharedMemoryPerBlockOptin is {smem_limit} B",
                crate::cuda::FA_PREFILL_HD128_SMEM_NEED
            );
            continue;
        }
        let nkt = nk * hd;
        let dim = nh * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let qs = gen_acts(nt * dim, 0x1005_0000 + hd as u64);
        let ks = gen_acts(nt * nkt, 0x1005_0100 + hd as u64);
        let vs = gen_acts(nt * nkt, 0x1005_0200 + hd as u64);
        let mut kbytes = vec![0u8; n_ctx * nkt * 2];
        let mut vbytes = vec![0u8; n_ctx * nkt * 2];
        kbytes[..nt * nkt * 2].copy_from_slice(&f16_bytes(&ks));
        vbytes[..nt * nkt * 2].copy_from_slice(&f16_bytes(&vs));

        let dq = CudaState::cuda_malloc(nt * dim * 4);
        let dk = CudaState::cuda_malloc(n_ctx * nkt * 2);
        let dv = CudaState::cuda_malloc(n_ctx * nkt * 2);
        let dpos = CudaState::cuda_malloc(nt * 4);
        let dplain = CudaState::cuda_malloc(nt * dim * 4);
        let dfused = CudaState::cuda_malloc(nt * dim * 4);
        let dskip = CudaState::cuda_malloc(nt * dim * 4);
        upload_f32(dq, &qs);
        upload_bytes(dk, &kbytes);
        upload_bytes(dv, &vbytes);
        upload_i32(dpos, &positions);
        let sentinel = vec![f32::from_bits(0x5A5A_5A5A); nt * dim];

        for kdr in [4i32, 8] {
            let nchunk = dim / 32;
            let nktile = nchunk.div_ceil(kdr as usize);
            assert_eq!(nktile * kdr as usize, nchunk);
            let qbytes = ntb * nktile * kdr as usize * 128 * 32;
            let sbytes = ntb * nktile * kdr as usize * 128 * 8;
            let q_ref = CudaState::cuda_malloc(qbytes);
            let s_ref = CudaState::cuda_malloc(sbytes);
            let q_fused = CudaState::cuda_malloc(qbytes);
            let s_fused = CudaState::cuda_malloc(sbytes);
            let q_skip = CudaState::cuda_malloc(qbytes);
            let s_skip = CudaState::cuda_malloc(sbytes);
            // The sda layout has unwritten padding words; initialize both arms
            // so the whole-buffer comparison is deterministic under allocator
            // reuse (see the #1002 producer test for the same layout).
            let zero_plane = vec![0u8; sbytes];
            upload_bytes(s_ref, &zero_plane);
            upload_bytes(s_fused, &zero_plane);
            upload_bytes(s_skip, &zero_plane);
            upload_f32(dskip, &sentinel);

            let rc = unsafe {
                launch_fa_prefill_kv(
                    dq as *const f32,
                    dk,
                    dv,
                    dplain as *mut f32,
                    dpos as *const i32,
                    0,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    nt as i32,
                    crate::cuda::KV_LAYOUT_F16,
                    2 * nkt,
                    st.stream(),
                )
            };
            assert_eq!(rc, 0, "ordinary FA launch failed (hd {hd})");
            let rc = unsafe {
                launch_fa_prefill_kv_q8(
                    dq as *const f32,
                    dk,
                    dv,
                    dfused as *mut f32,
                    dpos as *const i32,
                    0,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    nt as i32,
                    crate::cuda::KV_LAYOUT_F16,
                    2 * nkt,
                    q_fused as *mut u8,
                    s_fused as *mut u32,
                    nktile as i32,
                    kdr,
                    st.stream(),
                )
            };
            assert_eq!(rc, 0, "fused FA launch failed (hd {hd}, kdr {kdr})");
            let rc = unsafe {
                launch_fa_prefill_kv_q8_skip(
                    dq as *const f32,
                    dk,
                    dv,
                    dskip as *mut f32,
                    dpos as *const i32,
                    0,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    nt as i32,
                    crate::cuda::KV_LAYOUT_F16,
                    2 * nkt,
                    q_skip as *mut u8,
                    s_skip as *mut u32,
                    nktile as i32,
                    kdr,
                    st.stream(),
                )
            };
            assert_eq!(rc, 0, "skip-f32 FA launch failed (hd {hd}, kdr {kdr})");
            st.sync();

            assert_bits_eq(
                &download_f32(dplain, nt * dim),
                &download_f32(dfused, nt * dim),
                &format!("fused FA f32 output (hd {hd}, kdr {kdr})"),
            );
            unsafe {
                launch_quantize_q8_0_a_swz(
                    dplain as *const f32,
                    q_ref as *mut u8,
                    s_ref as *mut u32,
                    dim as i32,
                    nt as i32,
                    ntb as i32,
                    nktile as i32,
                    kdr,
                    st.stream(),
                );
            }
            st.sync();
            assert_bytes_eq(
                &download_bytes(q_ref, qbytes),
                &download_bytes(q_fused, qbytes),
                &format!("fused FA qs plane (hd {hd}, kdr {kdr})"),
            );
            assert_bytes_eq(
                &download_bytes(s_ref, sbytes),
                &download_bytes(s_fused, sbytes),
                &format!("fused FA sda plane (hd {hd}, kdr {kdr})"),
            );
            assert_bits_eq(
                &download_f32(dskip, nt * dim),
                &sentinel,
                &format!("skip-f32 FA f32 sentinel (hd {hd}, kdr {kdr})"),
            );
            assert_bytes_eq(
                &download_bytes(q_ref, qbytes),
                &download_bytes(q_skip, qbytes),
                &format!("skip-f32 FA qs plane (hd {hd}, kdr {kdr})"),
            );
            assert_bytes_eq(
                &download_bytes(s_ref, sbytes),
                &download_bytes(s_skip, sbytes),
                &format!("skip-f32 FA sda plane (hd {hd}, kdr {kdr})"),
            );
            for p in [q_ref, s_ref, q_fused, s_fused, q_skip, s_skip] {
                CudaState::cuda_free(p);
            }
        }
        for p in [dq, dk, dv, dpos, dplain, dfused, dskip] {
            CudaState::cuda_free(p);
        }
    }
}

/// #1081/#1084: the K-quant/legacy pad40 attention-output epilogue must be
/// byte-identical to `quantize_q8_0_pad40_t` over the whole padded plane, for
/// whole-256 and non-256 (tail-chunk) attention widths, both head dims, full
/// and partial 128-token tiles, and both modes (f32 retained / skipped).
/// It covers the official 0.5B 896 geometry (nh 14, nk 2, hd 64: 28 chunks
/// padded to 32), an hd-128 tail, edge tail distributions (T > nh and T=2/4/6),
/// and nt 20/64/65/129/130/192/200/2048. Planes are filled with 0x5A and
/// followed by a one-token-block guard so a missing tail zero-fill or an
/// out-of-bounds write (e.g. writing a second 64-token block of a partial last
/// tile) fails.
#[test]
fn pad40_attention_fused_kernel_matches_standalone() {
    fn assert_filled(bytes: &[u8], value: u8, what: &str) {
        if let Some(i) = bytes.iter().position(|&b| b != value) {
            panic!(
                "{what}: first unexpected byte at {i}: {:#04x} (expected {value:#04x})",
                bytes[i]
            );
        }
    }

    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let smem_limit = st.optin_smem_limit();
    let hd128_fa = smem_limit >= crate::cuda::FA_PREFILL_HD128_SMEM_NEED;
    const PLANE_FILL: u8 = 0x5A;
    // (label, nh, nk, hd, expected tail chunks nchunk_pad - nchunk)
    let shapes = [
        ("0.5b-896-hd64", 14usize, 2usize, 64usize, 4usize),
        ("896-hd128", 7, 1, 128, 4),
        ("tail6-gt-nh", 1, 1, 64, 6),
        ("tail4-gt-nh", 2, 1, 64, 4),
        ("tail2", 3, 1, 64, 2),
        ("384-hd128-tail", 3, 1, 128, 4),
        ("whole-256-hd64", 4, 2, 64, 0),
        ("whole-512-hd128", 4, 2, 128, 0),
    ];
    let nts = [20usize, 64, 65, 129, 130, 192, 200, 2048];

    // Launcher precondition: GQA groups must be integral (nh % nk == 0).
    {
        let dummy = CudaState::cuda_malloc(4096);
        let bad = unsafe {
            launch_fa_prefill_kv_pad40(
                dummy as *const f32,
                dummy,
                dummy,
                dummy as *mut f32,
                dummy as *const i32,
                0,
                7,
                2,
                128,
                0.125,
                20,
                crate::cuda::KV_LAYOUT_F16,
                256,
                dummy as *mut u8,
                dummy as *mut u8,
                st.stream(),
            )
        };
        assert_eq!(bad, -1, "non-integral GQA (nh=7, nk=2) must be refused");
        CudaState::cuda_free(dummy);
    }

    for (label, nh, nk, hd, want_tail) in shapes {
        if hd == 128 && !hd128_fa {
            eprintln!(
                "skipping the hd-128 shape {label}: the hd-128 FA prefill needs {} B of \
                 opt-in shared memory, but this device's queried \
                 cudaDevAttrMaxSharedMemoryPerBlockOptin is {smem_limit} B",
                crate::cuda::FA_PREFILL_HD128_SMEM_NEED
            );
            continue;
        }
        assert!(
            nh > 0 && nk > 0 && nh % nk == 0,
            "{label}: integral GQA required"
        );
        let nkt = nk * hd;
        let dim = nh * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let nchunk = dim / 32;
        let nchunk_pad = (nchunk + 7) & !7;
        let tail = nchunk_pad - nchunk;
        assert_eq!(tail, want_tail, "{label}: tail chunks");
        assert_eq!(
            dim % 256 == 0,
            tail == 0,
            "{label}: whole-256 and tail-exhaustive shapes are the intended cases"
        );

        for nt in nts {
            // n_ctx == nt is enough for the direct FA launches below; 2048
            // therefore exercises a 2048-token KV arena too.
            let n_ctx = nt;
            let positions: Vec<i32> = (0..nt as i32).collect();
            let shape_seed = ((nh as u64) << 16) | ((nk as u64) << 8) | hd as u64;
            let qs = gen_acts(nt * dim, 0x1084_0000 ^ shape_seed ^ (nt as u64));
            let ks = gen_acts(nt * nkt, 0x1084_0100 ^ shape_seed);
            let vs = gen_acts(nt * nkt, 0x1084_0200 ^ shape_seed);
            let kbytes = f16_bytes(&ks);
            let vbytes = f16_bytes(&vs);

            let ntb = nt.div_ceil(64);
            let qbytes = ntb * nchunk_pad * 2048;
            let sbytes = ntb * nchunk_pad * 256;
            // One full padded token block of guard catches a write past the
            // last allocated 64-token block (e.g. tb = ntb).
            let q_guard = nchunk_pad * 2048;
            let s_guard = nchunk_pad * 256;
            let q_total = qbytes + q_guard;
            let s_total = sbytes + s_guard;

            let dq = CudaState::cuda_malloc(nt * dim * 4);
            let dk = CudaState::cuda_malloc(n_ctx * nkt * 2);
            let dv = CudaState::cuda_malloc(n_ctx * nkt * 2);
            let dpos = CudaState::cuda_malloc(positions.len() * 4);
            let dplain = CudaState::cuda_malloc(nt * dim * 4);
            let dfused = CudaState::cuda_malloc(nt * dim * 4);
            let dskip = CudaState::cuda_malloc(nt * dim * 4);
            let q_ref = CudaState::cuda_malloc(q_total);
            let s_ref = CudaState::cuda_malloc(s_total);
            let q_fused = CudaState::cuda_malloc(q_total);
            let s_fused = CudaState::cuda_malloc(s_total);
            let q_skip = CudaState::cuda_malloc(q_total);
            let s_skip = CudaState::cuda_malloc(s_total);
            upload_f32(dq, &qs);
            upload_bytes(dk, &kbytes);
            upload_bytes(dv, &vbytes);
            upload_i32(dpos, &positions);
            // Fill planes (including guards) with a byte the kernels never write
            // so a missing zero-fill, a skipped block, or an out-of-bounds write
            // shows up in the comparisons.
            for p in [q_ref, q_fused, q_skip] {
                upload_bytes(p, &vec![PLANE_FILL; q_total]);
            }
            for p in [s_ref, s_fused, s_skip] {
                upload_bytes(p, &vec![PLANE_FILL; s_total]);
            }
            let sentinel = vec![f32::from_bits(0x5A5A_5A5A); nt * dim];
            upload_f32(dskip, &sentinel);

            let rc_plain = unsafe {
                launch_fa_prefill_kv(
                    dq as *const f32,
                    dk,
                    dv,
                    dplain as *mut f32,
                    dpos as *const i32,
                    0,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    nt as i32,
                    crate::cuda::KV_LAYOUT_F16,
                    2 * nkt,
                    st.stream(),
                )
            };
            assert_eq!(rc_plain, 0, "{label}: ordinary FA launch failed (nt {nt})");
            let rc_fused = unsafe {
                launch_fa_prefill_kv_pad40(
                    dq as *const f32,
                    dk,
                    dv,
                    dfused as *mut f32,
                    dpos as *const i32,
                    0,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    nt as i32,
                    crate::cuda::KV_LAYOUT_F16,
                    2 * nkt,
                    q_fused as *mut u8,
                    s_fused as *mut u8,
                    st.stream(),
                )
            };
            assert_eq!(
                rc_fused, 0,
                "{label}: pad40 fused FA launch failed (nt {nt})"
            );
            let rc_skip = unsafe {
                launch_fa_prefill_kv_pad40_skip(
                    dq as *const f32,
                    dk,
                    dv,
                    dskip as *mut f32,
                    dpos as *const i32,
                    0,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    nt as i32,
                    crate::cuda::KV_LAYOUT_F16,
                    2 * nkt,
                    q_skip as *mut u8,
                    s_skip as *mut u8,
                    st.stream(),
                )
            };
            assert_eq!(
                rc_skip,
                if tail == 0 { 0 } else { -1 },
                "{label}: skip-f32 must stay whole-256 (nt {nt})"
            );
            unsafe {
                launch_quantize_q8_0_pad40_t(
                    dplain as *const f32,
                    q_ref as *mut u8,
                    s_ref as *mut u8,
                    dim as i32,
                    nt as i32,
                    nchunk as i32,
                    ntb as i32,
                    st.stream(),
                );
            }
            st.sync();

            // Ordinary attention and the mode-1 fused epilogue must produce the
            // same f32 output (and skip-f32 must leave its buffer untouched).
            assert_bits_eq(
                &download_f32(dplain, nt * dim),
                &download_f32(dfused, nt * dim),
                &format!("{label}: pad40 fused f32 output (nt {nt})"),
            );
            assert_bits_eq(
                &download_f32(dskip, nt * dim),
                &sentinel,
                &format!("{label}: skip-f32 sentinel (nt {nt})"),
            );

            let qr = download_bytes(q_ref, q_total);
            let sr = download_bytes(s_ref, s_total);
            assert_filled(
                &qr[qbytes..],
                PLANE_FILL,
                &format!("{label}: standalone qs guard (nt {nt})"),
            );
            assert_filled(
                &sr[sbytes..],
                PLANE_FILL,
                &format!("{label}: standalone sda guard (nt {nt})"),
            );
            let qf = download_bytes(q_fused, q_total);
            let sf = download_bytes(s_fused, s_total);
            assert_bytes_eq(
                &qr[..qbytes],
                &qf[..qbytes],
                &format!("{label}: pad40 fused qs plane (nt {nt})"),
            );
            assert_bytes_eq(
                &sr[..sbytes],
                &sf[..sbytes],
                &format!("{label}: pad40 fused sda plane (nt {nt})"),
            );
            assert_filled(
                &qf[qbytes..],
                PLANE_FILL,
                &format!("{label}: fused qs guard (nt {nt})"),
            );
            assert_filled(
                &sf[sbytes..],
                PLANE_FILL,
                &format!("{label}: fused sda guard (nt {nt})"),
            );
            let qsk = download_bytes(q_skip, q_total);
            let ssk = download_bytes(s_skip, s_total);
            if tail == 0 {
                assert_bytes_eq(
                    &qr[..qbytes],
                    &qsk[..qbytes],
                    &format!("{label}: skip-f32 qs plane (nt {nt})"),
                );
                assert_bytes_eq(
                    &sr[..sbytes],
                    &ssk[..sbytes],
                    &format!("{label}: skip-f32 sda plane (nt {nt})"),
                );
                assert_filled(
                    &qsk[qbytes..],
                    PLANE_FILL,
                    &format!("{label}: skip-f32 qs guard (nt {nt})"),
                );
                assert_filled(
                    &ssk[sbytes..],
                    PLANE_FILL,
                    &format!("{label}: skip-f32 sda guard (nt {nt})"),
                );
            } else {
                assert_filled(
                    &qsk,
                    PLANE_FILL,
                    &format!("{label}: refused tail skip qs plane (nt {nt})"),
                );
                assert_filled(
                    &ssk,
                    PLANE_FILL,
                    &format!("{label}: refused tail skip sda plane (nt {nt})"),
                );
            }
            for p in [
                dq, dk, dv, dpos, dplain, dfused, dskip, q_ref, s_ref, q_fused, s_fused, q_skip,
                s_skip,
            ] {
                CudaState::cuda_free(p);
            }
        }
    }
}

/// #1005 stage-1 latency probe (manual): the actual Qwen3-0.6B attention shape
/// (nh 16, nk 8, hd 128, nt 2048). It launches the ordinary kernel, the Q8OUT
/// kernel and the standalone prepass three times each for an Nsight Systems
/// per-launch comparison. Run with `--ignored`;
/// `cargo test --release --features cuda --lib q80_swz_attention_fused_latency_probe -- --ignored`.
#[test]
#[ignore = "manual #1005 attention latency probe; run under Nsight Systems"]
fn q80_swz_attention_fused_latency_probe() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let (nh, nk, hd, nt, n_ctx) = (16usize, 8usize, 128usize, 2048usize, 2048usize);
    let nkt = nk * hd;
    let dim = nh * hd;
    let ntb = nt.div_ceil(128);
    let kdr = if st.mmq_kd <= 4 { 4i32 } else { 8i32 };
    let nchunk = dim / 32;
    let nktile = nchunk.div_ceil(kdr as usize);
    assert_eq!(nktile * kdr as usize, nchunk);
    let qbytes = ntb * nktile * kdr as usize * 128 * 32;
    let sbytes = ntb * nktile * kdr as usize * 128 * 8;
    let qs = gen_acts(nt * dim, 0x1005_1000);
    let ks = gen_acts(nt * nkt, 0x1005_1100);
    let vs = gen_acts(nt * nkt, 0x1005_1200);
    let positions: Vec<i32> = (0..nt as i32).collect();

    let dq = CudaState::cuda_malloc(nt * dim * 4);
    let dk = CudaState::cuda_malloc(n_ctx * nkt * 2);
    let dv = CudaState::cuda_malloc(n_ctx * nkt * 2);
    let dpos = CudaState::cuda_malloc(nt * 4);
    let dplain = CudaState::cuda_malloc(nt * dim * 4);
    let dfused = CudaState::cuda_malloc(nt * dim * 4);
    let q_ref = CudaState::cuda_malloc(qbytes);
    let s_ref = CudaState::cuda_malloc(sbytes);
    let q_fused = CudaState::cuda_malloc(qbytes);
    let s_fused = CudaState::cuda_malloc(sbytes);
    upload_f32(dq, &qs);
    upload_bytes(dk, &f16_bytes(&ks));
    upload_bytes(dv, &f16_bytes(&vs));
    upload_i32(dpos, &positions);
    println!("attention probe: nh={nh} nk={nk} hd={hd} nt={nt} kdr={kdr} ntb={ntb}");

    // One warmup iteration, then five measured ones. The standalone prepass
    // follows the ordinary attention immediately, matching the consumer order
    // whose launch #1005 removes; a prepass after the fused kernel would read a
    // cold f32 output and overprice itself.
    for iter in 0..6 {
        unsafe {
            let rc = launch_fa_prefill_kv(
                dq as *const f32,
                dk,
                dv,
                dplain as *mut f32,
                dpos as *const i32,
                0,
                nh as i32,
                nk as i32,
                hd as i32,
                1.0 / (hd as f32).sqrt(),
                nt as i32,
                crate::cuda::KV_LAYOUT_F16,
                2 * nkt,
                st.stream(),
            );
            assert_eq!(rc, 0, "ordinary FA launch in the latency probe");
            launch_quantize_q8_0_a_swz(
                dplain as *const f32,
                q_ref as *mut u8,
                s_ref as *mut u32,
                dim as i32,
                nt as i32,
                ntb as i32,
                nktile as i32,
                kdr,
                st.stream(),
            );
            let rc = launch_fa_prefill_kv_q8(
                dq as *const f32,
                dk,
                dv,
                dfused as *mut f32,
                dpos as *const i32,
                0,
                nh as i32,
                nk as i32,
                hd as i32,
                1.0 / (hd as f32).sqrt(),
                nt as i32,
                crate::cuda::KV_LAYOUT_F16,
                2 * nkt,
                q_fused as *mut u8,
                s_fused as *mut u32,
                nktile as i32,
                kdr,
                st.stream(),
            );
            assert_eq!(rc, 0, "fused FA launch in the latency probe");
        }
        if iter == 0 {
            st.sync();
        }
    }
    st.sync();
    for p in [
        dq, dk, dv, dpos, dplain, dfused, q_ref, s_ref, q_fused, s_fused,
    ] {
        CudaState::cuda_free(p);
    }
}

/// #1005: the host wrapper records the attention producer's plane under the
/// output pointer and the next q8_0 panel prepass hits it instead of launching.
///
/// #1037: this is an hd-128 q8_0 panel-fusion gate, so it needs both the
/// production q8_0 panel route (`mmq_active` and the panel/fusion gates) and an
/// hd-128 FA launch; a device without either skips with the queried facts.
#[test]
fn q80_swz_attention_host_records_the_panel_cache() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let smem_limit = st.optin_smem_limit();
    let panel_route = st.mmq_q80_swz_fusion_enabled();
    if !panel_route || smem_limit < crate::cuda::FA_PREFILL_HD128_SMEM_NEED {
        let cc = st.cc();
        eprintln!(
            "skipping: the hd-128 q8_0 attention panel cache needs the production q8_0 panel \
             route and an hd-128 FA prefill: mmq_active={}, q8_panel_fusion={}, sm={}.{} \
             (cc={cc}), cudaDevAttrMaxSharedMemoryPerBlockOptin={smem_limit} B (the hd-128 \
             FA need is {} B, `attention_prefill.cu`)",
            st.mmq_active(),
            panel_route,
            cc / 100,
            cc % 100,
            crate::cuda::FA_PREFILL_HD128_SMEM_NEED,
        );
        return;
    }
    let (nh, nk, hd) = (4usize, 2usize, 128usize);
    let (nt, n_ctx) = (200usize, 256usize);
    let nkt = nk * hd;
    let dim = nh * hd;
    let ntb = nt.div_ceil(128);
    let kdr = if st.mmq_kd <= 4 { 4usize } else { 8 };
    let nchunk = dim / 32;
    let nktile = nchunk.div_ceil(kdr);
    assert_eq!(nktile * kdr, nchunk);
    let qs = gen_acts(nt * dim, 0x1005_2000);
    let ks = gen_acts(nt * nkt, 0x1005_2100);
    let vs = gen_acts(nt * nkt, 0x1005_2200);
    let positions: Vec<i32> = (0..nt as i32).collect();
    let dq = CudaState::cuda_malloc(nt * dim * 4);
    let dk = CudaState::cuda_malloc(n_ctx * nkt * 2);
    let dv = CudaState::cuda_malloc(n_ctx * nkt * 2);
    let dpos = CudaState::cuda_malloc(nt * 4);
    let do_ = CudaState::cuda_malloc(nt * dim * 4);
    upload_f32(dq, &qs);
    let mut kbytes = vec![0u8; n_ctx * nkt * 2];
    kbytes[..nt * nkt * 2].copy_from_slice(&f16_bytes(&ks));
    upload_bytes(dk, &kbytes);
    let mut vbytes = vec![0u8; n_ctx * nkt * 2];
    vbytes[..nt * nkt * 2].copy_from_slice(&f16_bytes(&vs));
    upload_bytes(dv, &vbytes);
    upload_i32(dpos, &positions);

    st.clear_mmq_cache();
    crate::testfail::reset_checked();
    let fused = st.gqa_attn_kv_prefill_q8(
        dq,
        dk,
        dv,
        do_,
        dpos,
        0,
        crate::cuda::KV_LAYOUT_F16,
        nh,
        nk,
        hd,
        1.0 / (hd as f32).sqrt(),
        2 * nkt,
        nt,
        n_ctx,
        false,
    );
    assert!(fused, "the host wrapper must take the fused attention path");
    assert!(
        crate::testfail::checked("cuda_attn_q80_fused") > 0,
        "the fused observation counter must move"
    );
    st.sync();
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("attention producer records a cache entry");
        assert!(c.active && c.qa_swz && !c.transposed && !c.dead_write);
        assert_eq!(c.key, (do_ as usize, nt, dim));
        assert_eq!(c.key_swz, (do_ as usize, dim, nt, kdr));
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
            do_ as *const f32,
            dim as i32,
            nt as i32,
            st.stream(),
            kdr as i32,
        )
    };
    assert_eq!(hit.0, qptr.0 as usize);
    st.sync();
    assert_bytes_eq(
        &download_bytes(qptr.0, 16),
        &sentinel,
        "attention panel prepass must not have run on the producer's cache hit",
    );

    // #1006: the skip-f32 attention host variant must record dead_write and
    // leave the f32 output at its sentinel while still writing the plane.
    let do_skip = CudaState::cuda_malloc(nt * dim * 4);
    let f32_sentinel = vec![f32::from_bits(0x5A5A_5A5A); nt * dim];
    upload_f32(do_skip, &f32_sentinel);
    st.clear_mmq_cache();
    crate::testfail::reset_checked();
    let fused_skip = st.gqa_attn_kv_prefill_q8(
        dq,
        dk,
        dv,
        do_skip,
        dpos,
        0,
        crate::cuda::KV_LAYOUT_F16,
        nh,
        nk,
        hd,
        1.0 / (hd as f32).sqrt(),
        2 * nkt,
        nt,
        n_ctx,
        true,
    );
    assert!(
        fused_skip,
        "the skip-f32 attention host variant must still fuse"
    );
    assert!(
        crate::testfail::checked("cuda_attn_q80_skip") > 0,
        "the skip-f32 observation counter must move"
    );
    st.sync();
    assert_bits_eq(
        &download_f32(do_skip, nt * dim),
        &f32_sentinel,
        "skip-f32 attention must leave the f32 output untouched",
    );
    {
        let map = st.mmq_cache.lock().unwrap();
        let c = map
            .get(&current_stream_key())
            .expect("skip-f32 attention records a cache entry");
        assert!(
            c.active && c.qa_swz && !c.transposed && c.dead_write,
            "skip-f32 attention must mark the cache entry dead_write"
        );
        assert_eq!(c.key, (do_skip as usize, nt, dim));
        assert_eq!(c.key_swz, (do_skip as usize, dim, nt, kdr));
    }
    st.clear_mmq_cache();
    for p in [dq, dk, dv, dpos, do_, do_skip] {
        CudaState::cuda_free(p);
    }
}
