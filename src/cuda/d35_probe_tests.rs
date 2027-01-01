//! `#[cfg(test)] mod d35_probe_tests` for `src/cuda.rs` — extracted so a non-test
//! build does not parse it. See the parent module for the docs.
use super::*;

fn device() -> Option<&'static CudaState> {
    CudaState::init();
    CudaState::get()
}

fn dev_alloc(bytes: usize) -> *mut std::ffi::c_void {
    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
    let err = unsafe { cudaMalloc(&mut p, bytes) };
    assert_eq!(err, 0, "cudaMalloc failed");
    p
}

fn h2d_f32(dst: *mut std::ffi::c_void, src: &[f32]) {
    let err = unsafe {
        cudaMemcpy(
            dst,
            src.as_ptr() as *const std::ffi::c_void,
            src.len() * 4,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    };
    assert_eq!(err, 0);
}

fn d2h_f32(src: *mut std::ffi::c_void, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let err = unsafe {
        cudaMemcpy(
            out.as_mut_ptr() as *mut std::ffi::c_void,
            src as *const std::ffi::c_void,
            n * 4,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        )
    };
    assert_eq!(err, 0);
    out
}

/// D2H readback of a raw byte buffer (multi-row q8 planes).
fn d2h_u8(src: *mut std::ffi::c_void, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    let err = unsafe {
        cudaMemcpy(
            out.as_mut_ptr() as *mut std::ffi::c_void,
            src as *const std::ffi::c_void,
            n,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        )
    };
    assert_eq!(err, 0);
    out
}

/// D2H readback of this stream's decode q8 scratch (private-field probe).
/// #188 made the scratch per stream, so the slot is read through the
/// accessor rather than a process-wide `(ptr, size)` mutex.
fn read_q8(st: &CudaState, bytes: usize) -> Vec<u8> {
    let (ptr, size) = st.buf_q8_decode.slot();
    assert!(size >= bytes, "q8 scratch smaller than probe readback");
    let mut out = vec![0u8; bytes];
    let err = unsafe {
        cudaMemcpy(
            out.as_mut_ptr() as *mut std::ffi::c_void,
            ptr.0 as *const std::ffi::c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        )
    };
    assert_eq!(err, 0);
    out
}

/// Deterministic activation with real-model spread (RMSNorm outputs reach
/// ±3 and some 32-blocks are near-zero).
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

/// Valid finite q4_K bytes (od x id), deterministic per (r, ib).
fn gen_q4_k(od: usize, id: usize) -> Vec<u8> {
    let nbe = id / 256;
    let mut b = Vec::with_capacity(od * nbe * 144);
    for r in 0..od {
        for ib in 0..nbe {
            let d = 0.031f32 + 0.005 * ((r * 7 + ib * 3) % 5) as f32;
            let dmin = 0.002f32 + 0.001 * ((r * 3 + ib) % 4) as f32;
            b.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            b.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
            for j in 0..12 {
                b.push(((r * 31 + j * 17 + ib * 5) % 63) as u8);
            }
            for j in 0..128 {
                let lo = ((r * 13 + j * 7 + ib * 3) % 15) as u8;
                let hi = ((r * 5 + j * 11 + ib * 2) % 15) as u8;
                b.push(lo | (hi << 4));
            }
        }
    }
    b
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// D3-5 1a bitwise probe: fused-producer q8 epilogues vs the standalone
/// quantize kernel — identical pad40 bytes, identical f32 producer
/// outputs, bit-identical MMVQ outputs through the cache-hit path.
#[test]
fn cuda_embed_rows_q4_1_reference() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let (vocab, d) = (5usize, 64usize);
    let nb = d / 32;
    // synthetic Q4_1 blocks (20B: f16 d, f16 m, 16 nibble bytes)
    let mut w = vec![0u8; vocab * nb * 20];
    for r in 0..vocab {
        for b in 0..nb {
            let off = (r * nb + b) * 20;
            let dbits = 0x3800u16.wrapping_add(((r * 7 + b * 3) as u16) * 64);
            let mbits = 0x3800u16.wrapping_add(((r * 5 + b) as u16) * 32);
            w[off..off + 2].copy_from_slice(&dbits.to_le_bytes());
            w[off + 2..off + 4].copy_from_slice(&mbits.to_le_bytes());
            for j in 0..16usize {
                w[off + 4 + j] = ((j * 17 + r * 13 + b * 29) & 0xFF) as u8;
            }
        }
    }
    st.register_weight("q41_embed_w", &w);
    let wptr = st.get_weight_ptr("q41_embed_w").unwrap();
    // row ids travel as I32-as-f32 bit patterns (graph rule §4)
    let ids: Vec<i32> = vec![0, 3, 4, 1];
    let nt = ids.len();
    let ids_f: Vec<f32> = ids.iter().map(|&i| f32::from_bits(i as u32)).collect();
    let dids = dev_alloc(nt * 4);
    h2d_f32(dids, &ids_f);
    let dout = dev_alloc(nt * d * 4);
    st.embed_rows_on_gpu(TensorType::Q4_1, wptr, dids, dout, d, nt, false)
        .unwrap();
    let got = d2h_f32(dout, nt * d);
    for (t, &row) in ids.iter().enumerate() {
        for b in 0..nb {
            let off = (row as usize * nb + b) * 20;
            let dv = half::f16::from_bits(u16::from_le_bytes([w[off], w[off + 1]])).to_f32();
            let mv = half::f16::from_bits(u16::from_le_bytes([w[off + 2], w[off + 3]])).to_f32();
            for j in 0..16usize {
                let lo = (w[off + 4 + j] & 0x0F) as f32;
                let hi = (w[off + 4 + j] >> 4) as f32;
                // the kernel's d*q+m may compile to a fused multiply-add;
                // accept either rounding (both are one-ulp forms)
                for (e, v) in [(b * 32 + j, lo), (b * 32 + j + 16, hi)] {
                    let sep = dv * v + mv;
                    let fma = dv.mul_add(v, mv);
                    assert!(
                        got[t * d + e] == sep || got[t * d + e] == fma,
                        "row {row} elem {e}: got {} want {sep} (fma {fma})",
                        got[t * d + e]
                    );
                }
            }
        }
    }
}

#[test]
fn cuda_decode_a_quant_fuse_bitwise() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let eps = 1e-5f32;

    // ---- rms probe: d 5120 (14B hidden) -> q4_K matmul (MMVQ gate) ----
    let (d, od) = (5120usize, 256usize);
    let x = gen_acts(d, 0x9E37);
    let w: Vec<f32> = (0..d).map(|i| 0.5 + 0.001 * (i % 17) as f32).collect();
    let dx = dev_alloc(d * 4);
    h2d_f32(dx, &x);
    let dw = dev_alloc(d * 4);
    h2d_f32(dw, &w);
    let dy_a = dev_alloc(d * 4);
    let dy_b = dev_alloc(d * 4);
    let do_a = dev_alloc(od * 4);
    let do_b = dev_alloc(od * 4);
    st.register_weight("d35_probe_w4", &gen_q4_k(od, d));
    let wq = st
        .get_weight_ptr("d35_probe_w4")
        .expect("weight registered");

    // path A (pre-D3-5 shape): plain rms; matmul cache-cleared -> the
    // standalone quantize launch inside the decode matmul
    st.clear_mmq_cache();
    st.rms_norm(dx, Some(dw), dy_a, d, 1, eps);
    st.matmul_f32_ptr_layout(wq, TensorType::Q4_K, dy_a, do_a, od, d, 1, false)
        .unwrap();
    let q8_a = read_q8(st, (d / 32) * 40);

    // path B: fused rms (records the plane) + matmul (cache hit)
    st.clear_mmq_cache();
    st.rms_norm_quant_on_gpu(dx, dw, dy_b, d, 1, eps);
    st.matmul_f32_ptr_layout(wq, TensorType::Q4_K, dy_b, do_b, od, d, 1, false)
        .unwrap();
    let q8_b = read_q8(st, (d / 32) * 40);

    assert_eq!(q8_a, q8_b, "rms epilogue q8 bytes differ from standalone");
    let y_a = d2h_f32(dy_a, d);
    let y_b = d2h_f32(dy_b, d);
    assert!(
        bits_eq(&y_a, &y_b),
        "fused rms f32 output not bit-identical"
    );
    let o_a = d2h_f32(do_a, od);
    let o_b = d2h_f32(do_b, od);
    assert!(bits_eq(&o_a, &o_b), "MMVQ output diverged (rms path)");

    // ---- swiglu probe: n 2048 (down id, q4_K MMVQ gate) ----
    let (nf, odf) = (2048usize, 256usize);
    let gate = gen_acts(nf, 0x1234);
    let up = gen_acts(nf, 0x5678);
    let mut buf = vec![0f32; 2 * nf];
    buf[..nf].copy_from_slice(&gate);
    buf[nf..].copy_from_slice(&up);
    let db_a = dev_alloc(2 * nf * 4);
    h2d_f32(db_a, &buf);
    let db_b = dev_alloc(2 * nf * 4);
    h2d_f32(db_b, &buf);
    let da_a = dev_alloc(odf * 4);
    let da_b = dev_alloc(odf * 4);
    st.register_weight("d35_probe_w4b", &gen_q4_k(odf, nf));
    let wq2 = st
        .get_weight_ptr("d35_probe_w4b")
        .expect("weight registered");

    st.clear_mmq_cache();
    st.swiglu_f32_off_on_gpu(db_a, nf, nf);
    st.matmul_f32_ptr_layout(wq2, TensorType::Q4_K, db_a, da_a, odf, nf, 1, false)
        .unwrap();
    let q8_a2 = read_q8(st, (nf / 32) * 40);

    st.clear_mmq_cache();
    st.swiglu_quant_off_on_gpu(db_b, nf, nf);
    st.matmul_f32_ptr_layout(wq2, TensorType::Q4_K, db_b, da_b, odf, nf, 1, false)
        .unwrap();
    let q8_b2 = read_q8(st, (nf / 32) * 40);

    assert_eq!(
        q8_a2, q8_b2,
        "swiglu epilogue q8 bytes differ from standalone"
    );
    let bu_a = d2h_f32(db_a, 2 * nf);
    let bu_b = d2h_f32(db_b, 2 * nf);
    assert!(
        bits_eq(&bu_a, &bu_b),
        "fused swiglu f32 output not bit-identical"
    );
    let oa_a = d2h_f32(da_a, odf);
    let oa_b = d2h_f32(da_b, odf);
    assert!(bits_eq(&oa_a, &oa_b), "MMVQ output diverged (swiglu path)");
}

/// #1194: the decode two-input SwiGLU producer (`swiglu_f32_quant_pad40`)
/// must be bit-identical to the unfused pair (`swiglu_f32` + standalone
/// `quantize_q8_0_pad40`) at every supported hidden size — the f32 output
/// bits, the pad40 q8_0 bytes and the following q8_0 MMVQ output bits —
/// through the decode MmqCache path (the plane recorded against `dst`), and
/// the no-quant fallback (`MINFER_NO_DECODE_A_FUSE`, plain `swiglu_f32`) must
/// write the same f32 bits and leave the cache empty so the matmul pays its
/// standalone quantize. Includes 7B's `nf = 18944`.
#[test]
fn cuda_swiglu_f32_quant_pad40_fused_bitwise() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let od = 32usize;
    let dims = [64usize, 96, 512, 896, 1024, 1536, 2048, 3584, 4096, 18944];

    for &d in &dims {
        let nb = d / 32;
        // synthetic q8_0 weights (od x d): f16 scale + 32 signed bytes per block
        let mut w = Vec::with_capacity(od * nb * 34);
        for r in 0..od {
            for b in 0..nb {
                let sc = 0.01f32 + 0.001 * ((r + b) % 7) as f32;
                w.extend_from_slice(&half::f16::from_f32(sc).to_le_bytes());
                for j in 0..32usize {
                    let q = ((r * 37 + b * 11 + j * 5) % 251) as i32 - 125;
                    w.push(q as i8 as u8);
                }
            }
        }
        let name = format!("swigluq_parity_w_{d}");
        st.register_weight(&name, &w);
        let wptr = st.get_weight_ptr(&name).expect("weight registered");

        let gate = gen_acts(d, 0x1194 ^ (d as u64));
        let up = gen_acts(d, 0x1194_0001 ^ (d as u64));
        let dgate = dev_alloc(d * 4);
        let dup = dev_alloc(d * 4);
        h2d_f32(dgate, &gate);
        h2d_f32(dup, &up);
        let dsw_a = dev_alloc(d * 4);
        let dsw_b = dev_alloc(d * 4);
        let dq_a = dev_alloc(nb * 40);
        let do_a = dev_alloc(od * 4);
        let do_b = dev_alloc(od * 4);
        let stream = st.stream();

        // path A (unfused): swiglu_f32 + standalone quantize_q8_0_pad40, then
        // the cache-cleared matmul (which quantizes again internally and runs
        // the decode MMVQ kernel).
        st.clear_mmq_cache();
        st.swiglu_f32(dgate, dup, dsw_a, d);
        unsafe {
            launch_quantize_q8_0_pad40(
                dsw_a as *const f32,
                dq_a as *mut u8,
                d as i32,
                1,
                stream,
                0,
            );
        }
        let err = unsafe { cudaStreamSynchronize(stream) };
        assert_eq!(err, 0, "d={d}: sync failed after the unfused producer");
        let q8_a = d2h_u8(dq_a, nb * 40);
        let sw_a = d2h_f32(dsw_a, d);
        st.q8_0_decode_mmvq(wptr, dsw_a, do_a, od, d, 1);
        let out_a = d2h_f32(do_a, od);

        // path B (fused decode producer): one launch writes dst + pad40 plane
        // and records it against dst; the following MMVQ matmul hits the plane
        // and skips its standalone quantize launch.
        st.clear_mmq_cache();
        st.swiglu_f32_quant_on_gpu(dgate, dup, dsw_b, d);
        let recorded = st.mmq_cache.lock().unwrap().values().any(|c| {
            c.active
                && !c.transposed
                && !c.dead_write
                && c.key == (dsw_b as usize, 1, d)
                && c.q8 != 0
        });
        assert!(
            recorded,
            "d={d}: fused two-input swiglu producer did not record the pad40 plane against its dst pointer"
        );
        let err = unsafe { cudaStreamSynchronize(stream) };
        assert_eq!(err, 0, "d={d}: sync failed after the fused producer");
        let q8_b = read_q8(st, nb * 40);
        let sw_b = d2h_f32(dsw_b, d);
        st.q8_0_decode_mmvq(wptr, dsw_b, do_b, od, d, 1);
        let out_b = d2h_f32(do_b, od);

        assert!(
            bits_eq(&sw_a, &sw_b),
            "d={d}: fused two-input swiglu f32 output not bit-identical"
        );
        for blk in 0..nb {
            let off = blk * 40;
            assert_eq!(
                &q8_a[off..off + 2],
                &q8_b[off..off + 2],
                "d={d} block {blk}: fused pad40 f16 scale differs"
            );
            assert_eq!(
                &q8_a[off + 4..off + 40],
                &q8_b[off + 4..off + 40],
                "d={d} block {blk}: fused pad40 payload/sum differs"
            );
        }
        assert!(
            bits_eq(&out_a, &out_b),
            "d={d}: q8_0 MMVQ output diverged (fused two-input swiglu path)"
        );

        // path C: no-quant form (the MINFER_NO_DECODE_A_FUSE shape) — plain
        // swiglu_f32 writes the same f32 bits, records nothing, and the
        // matmul's standalone quantize yields the same bytes and result.
        st.clear_mmq_cache();
        st.swiglu_f32(dgate, dup, dsw_b, d);
        let recorded_c = st.mmq_cache.lock().unwrap().values().any(|c| c.active);
        assert!(
            !recorded_c,
            "d={d}: plain swiglu_f32 must not record a pad40 plane"
        );
        let sw_c = d2h_f32(dsw_b, d);
        assert!(
            bits_eq(&sw_a, &sw_c),
            "d={d}: no-quant swiglu f32 output not bit-identical"
        );
        st.q8_0_decode_mmvq(wptr, dsw_b, do_b, od, d, 1);
        let out_c = d2h_f32(do_b, od);
        assert!(
            bits_eq(&out_a, &out_c),
            "d={d}: q8_0 MMVQ output diverged (no-quant path)"
        );

        for p in [dgate, dup, dsw_a, dsw_b, dq_a, do_a, do_b] {
            let err = unsafe { cudaFree(p) };
            assert_eq!(err, 0, "cudaFree failed");
        }
    }
}

/// #1182: the one-pass fused `rms_norm_quant_pad40` epilogue must stay
/// bit-identical to the unfused chain (`rms_norm_f32` + standalone
/// `quantize_q8_0_pad40`) at every supported hidden size — the small 8-lane
/// shapes (d 64/96), the one-pass widths (896..4096) and the two-pass 5120 —
/// through the decode MmqCache path, and for n > 1 rows through the raw
/// launchers. Compares y f32 bits, pad40 q8 bytes and the following q8_0
/// MMVQ output bits.
#[test]
fn cuda_rms_norm_quant_pad40_fused_bitwise_across_hidden_dims() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let eps = 1e-5f32;
    let od = 32usize;
    let dims = [
        64usize, 96, 896, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120,
    ];

    for &d in &dims {
        let nb = d / 32;
        // synthetic q8_0 weights (od x d): f16 scale + 32 signed bytes per block
        let mut w = Vec::with_capacity(od * nb * 34);
        for r in 0..od {
            for b in 0..nb {
                let sc = 0.01f32 + 0.001 * ((r + b) % 7) as f32;
                w.extend_from_slice(&half::f16::from_f32(sc).to_le_bytes());
                for j in 0..32usize {
                    let q = ((r * 37 + b * 11 + j * 5) % 251) as i32 - 125;
                    w.push(q as i8 as u8);
                }
            }
        }
        let name = format!("rnq_parity_w_{d}");
        st.register_weight(&name, &w);
        let wptr = st.get_weight_ptr(&name).expect("weight registered");

        let x = gen_acts(d, 0x1182 ^ (d as u64));
        let wrow: Vec<f32> = (0..d).map(|i| 0.5 + 0.001 * (i % 17) as f32).collect();
        let dx = dev_alloc(d * 4);
        h2d_f32(dx, &x);
        let dw = dev_alloc(d * 4);
        h2d_f32(dw, &wrow);
        let dy_a = dev_alloc(d * 4);
        let dy_b = dev_alloc(d * 4);
        let do_a = dev_alloc(od * 4);
        let do_b = dev_alloc(od * 4);

        // path A (unfused): rms_norm_f32, then the decode matmul's standalone
        // quantize_q8_0_pad40 — cache cleared so it actually launches
        st.clear_mmq_cache();
        st.rms_norm(dx, Some(dw), dy_a, d, 1, eps);
        st.q8_0_decode_mmvq(wptr, dy_a, do_a, od, d, 1);
        let q8_a = read_q8(st, nb * 40);

        // path B (fused): the one-pass producer records the plane; the matmul
        // group hits the cache
        st.clear_mmq_cache();
        st.rms_norm_quant_on_gpu(dx, dw, dy_b, d, 1, eps);
        st.q8_0_decode_mmvq(wptr, dy_b, do_b, od, d, 1);
        let q8_b = read_q8(st, nb * 40);

        assert_eq!(
            q8_a, q8_b,
            "d={d}: fused pad40 q8 bytes differ from standalone"
        );
        let y_a = d2h_f32(dy_a, d);
        let y_b = d2h_f32(dy_b, d);
        assert!(
            bits_eq(&y_a, &y_b),
            "d={d}: fused rms f32 output not bit-identical"
        );
        let o_a = d2h_f32(do_a, od);
        let o_b = d2h_f32(do_b, od);
        assert!(bits_eq(&o_a, &o_b), "d={d}: q8_0 MMVQ output diverged");

        for p in [dx, dw, dy_a, dy_b, do_a, do_b] {
            let err = unsafe { cudaFree(p) };
            assert_eq!(err, 0, "cudaFree failed");
        }
    }

    // n > 1: the launch grid is n rows and each row's q8 plane is row-strided
    // (the #162 fixture launches n = 8); compared directly against
    // rms_norm_f32 + standalone quantize_q8_0_pad40.
    let (d, n) = (1024usize, 3usize);
    let nb = d / 32;
    let x = gen_acts(n * d, 0x1182_0001);
    let wrow: Vec<f32> = (0..d).map(|i| 0.5 + 0.001 * (i % 17) as f32).collect();
    let dx = dev_alloc(n * d * 4);
    h2d_f32(dx, &x);
    let dw = dev_alloc(d * 4);
    h2d_f32(dw, &wrow);
    let dy_a = dev_alloc(n * d * 4);
    let dy_b = dev_alloc(n * d * 4);
    let q8_a = dev_alloc(n * nb * 40);
    let q8_b = dev_alloc(n * nb * 40);
    let stream = st.stream();
    st.rms_norm(dx, Some(dw), dy_a, d, n, eps);
    unsafe {
        launch_quantize_q8_0_pad40(
            dy_a as *const f32,
            q8_a as *mut u8,
            d as i32,
            n as i32,
            stream,
            0,
        );
        launch_rms_norm_quant_pad40(
            dx as *const f32,
            dw as *const f32,
            dy_b as *mut f32,
            q8_b as *mut u8,
            d as i32,
            eps,
            n as i32,
            stream,
        );
    }
    let err = unsafe { cudaStreamSynchronize(stream) };
    assert_eq!(err, 0, "cudaStreamSynchronize failed");
    // A pad40 block is 40 B: f16 scale at [0,2), payload at [4,36), i32 sum at
    // [36,40); bytes [2,4) are unread padding (the two kernels do not write
    // them, and a fresh cudaMalloc block may hold anything there), so compare
    // the used bytes block by block.
    let qa = d2h_u8(q8_a, n * nb * 40);
    let qb = d2h_u8(q8_b, n * nb * 40);
    for b in 0..n * nb {
        let off = b * 40;
        assert_eq!(
            &qa[off..off + 2],
            &qb[off..off + 2],
            "n={n}, d={d}, block {b}: multi-row fused pad40 f16 scale differs"
        );
        assert_eq!(
            &qa[off + 4..off + 40],
            &qb[off + 4..off + 40],
            "n={n}, d={d}, block {b}: multi-row fused pad40 payload/sum differs"
        );
    }
    let y_a = d2h_f32(dy_a, n * d);
    let y_b = d2h_f32(dy_b, n * d);
    assert!(
        bits_eq(&y_a, &y_b),
        "n={n}, d={d}: multi-row fused rms f32 output not bit-identical"
    );
    for p in [dx, dw, dy_a, dy_b, q8_a, q8_b] {
        let err = unsafe { cudaFree(p) };
        assert_eq!(err, 0, "cudaFree failed");
    }
}

/// #1185: the decode attention-output pad40 fusion — `gqa_attn_split_combine`
/// writing the pad40 plane from its register values beside the f32 `o` row —
/// must be bit-identical to the unfused chain (`gqa_attn_split` + the
/// following o_proj MatMul's standalone `quantize_q8_0_pad40`) across the
/// supported head/shape space and all three KV layouts, through the MmqCache
/// hit path. Compares `o` bits, pad40 q8 bytes and the q8_0 MMVQ output bits.
#[test]
fn cuda_decode_attn_output_pad40_fused_bitwise() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let nkv = 5usize;
    let od = 32usize;
    let shapes = [
        (16usize, 128usize, KV_LAYOUT_F16),
        (14, 64, KV_LAYOUT_F16),
        (28, 128, KV_LAYOUT_F16),
        (32, 128, KV_LAYOUT_F16),
        (40, 128, KV_LAYOUT_F16),
        (16, 128, KV_LAYOUT_F32),
        (16, 128, KV_LAYOUT_Q8_0),
    ];
    for (si, &(nh, hd, layout)) in shapes.iter().enumerate() {
        let nk = 2usize.min(nh);
        let nkt = nk * hd;
        let dim = nh * hd;
        let nb = dim / 32;
        let scale = (hd as f32).sqrt().recip();
        // synthetic q8_0 o_proj weight (od x dim): f16 scale + 32 signed bytes
        let mut w = Vec::with_capacity(od * nb * 34);
        for r in 0..od {
            for b in 0..nb {
                let sc = 0.01f32 + 0.001 * ((r + b) % 7) as f32;
                w.extend_from_slice(&half::f16::from_f32(sc).to_le_bytes());
                for j in 0..32usize {
                    let q = ((r * 37 + b * 11 + j * 5) % 251) as i32 - 125;
                    w.push(q as i8 as u8);
                }
            }
        }
        let wname = format!("attn_q8_parity_w_{si}");
        st.register_weight(&wname, &w);
        let wptr = st.get_weight_ptr(&wname).expect("weight registered");

        let row_bytes = match layout {
            KV_LAYOUT_F16 => nkt * 2,
            KV_LAYOUT_F32 => nkt * 4,
            KV_LAYOUT_Q8_0 => nkt / 32 * 34,
            _ => unreachable!(),
        };
        let dq = dev_alloc(dim * 4);
        h2d_f32(dq, &gen_acts(dim, 0x1185 ^ (si as u64)));
        let dk = dev_alloc(row_bytes * nkv);
        let dv = dev_alloc(row_bytes * nkv);
        let copy_h2d = |dst: *mut std::ffi::c_void, bytes: &[u8]| {
            let err = unsafe {
                cudaMemcpy(
                    dst,
                    bytes.as_ptr() as *const std::ffi::c_void,
                    bytes.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            };
            assert_eq!(err, 0, "cudaMemcpy H2D failed");
        };
        match layout {
            KV_LAYOUT_F16 => {
                let mk = |seed: f32, n: usize| -> Vec<u8> {
                    let mut out = Vec::with_capacity(n * 2);
                    for i in 0..n {
                        let v = ((i as f32 * 0.37 + seed).sin()) * 1.5;
                        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                    }
                    out
                };
                copy_h2d(dk, &mk(0.1, nkv * nkt));
                copy_h2d(dv, &mk(0.9, nkv * nkt));
            }
            KV_LAYOUT_F32 => {
                let mk = |seed: f32, n: usize| -> Vec<u8> {
                    let mut out = Vec::with_capacity(n * 4);
                    for i in 0..n {
                        let v = ((i as f32 * 0.37 + seed).sin()) * 1.5;
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                };
                copy_h2d(dk, &mk(0.1, nkv * nkt));
                copy_h2d(dv, &mk(0.9, nkv * nkt));
            }
            KV_LAYOUT_Q8_0 => {
                let mk = |seed: f32, n: usize| -> Vec<u8> {
                    let mut out = Vec::with_capacity(n / 32 * 34);
                    for b in 0..n / 32 {
                        let d = 0.02f32 + 0.001 * ((b + 1) % 5) as f32;
                        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                        for j in 0..32usize {
                            let k = (b * 32 + j) as f32 * 0.37 + seed;
                            let q = ((k.sin() * 90.0) as i32).clamp(-127, 127);
                            out.push(q as i8 as u8);
                        }
                    }
                    out
                };
                copy_h2d(dk, &mk(0.1, nkv * nkt));
                copy_h2d(dv, &mk(0.9, nkv * nkt));
            }
            _ => unreachable!(),
        }
        let dpos = dev_alloc(4);
        h2d_f32(dpos, &[f32::from_bits((nkv - 1) as u32)]);
        let o_a = dev_alloc(dim * 4);
        let o_b = dev_alloc(dim * 4);
        let out_a = dev_alloc(od * 4);
        let out_b = dev_alloc(od * 4);

        // unfused: attention combine, then the MatMul's standalone quantize
        st.clear_mmq_cache();
        st.gqa_attn_split(
            dq, dk, dv, o_a, dpos, 0, nh, nk, hd, scale, layout, row_bytes, 0,
        );
        st.q8_0_decode_mmvq(wptr, o_a, out_a, od, dim, 1);
        let err = unsafe { cudaStreamSynchronize(st.stream()) };
        assert_eq!(err, 0, "cudaStreamSynchronize failed");
        let q8_a = read_q8(st, nb * 40);

        // fused: combine writes + records the plane; the MatMul hits it
        st.clear_mmq_cache();
        st.gqa_attn_split_quant(
            dq, dk, dv, o_b, dpos, 0, nh, nk, hd, scale, layout, row_bytes, 0,
        );
        st.q8_0_decode_mmvq(wptr, o_b, out_b, od, dim, 1);
        let err = unsafe { cudaStreamSynchronize(st.stream()) };
        assert_eq!(err, 0, "cudaStreamSynchronize failed");
        let q8_b = read_q8(st, nb * 40);

        assert_eq!(
            q8_a, q8_b,
            "nh={nh}, hd={hd}, layout={layout}: fused attention-output pad40 q8 bytes differ"
        );
        let ya = d2h_f32(o_a, dim);
        let yb = d2h_f32(o_b, dim);
        assert!(
            bits_eq(&ya, &yb),
            "nh={nh}, hd={hd}, layout={layout}: fused combine f32 output not bit-identical"
        );
        let oa = d2h_f32(out_a, od);
        let ob = d2h_f32(out_b, od);
        assert!(
            bits_eq(&oa, &ob),
            "nh={nh}, hd={hd}, layout={layout}: q8_0 MMVQ output diverged"
        );
        for ptr in [dq, dk, dv, dpos, o_a, o_b, out_a, out_b] {
            let err = unsafe { cudaFree(ptr) };
            assert_eq!(err, 0, "cudaFree failed");
        }
    }
}

/// #1228: the fused f16 hd-128 causal incumbent decode attention (one block per
/// head, the 32 split partials in shared memory, the shared combine body) must
/// produce the same `o` bits and pad40 q8 bytes as the partial+combine pair.
/// The same-binary `no_attn_fuse` opt-out must select the pair, the default must
/// select the fused launch, and the unknown-nkv (dual) arm must stay on the pair.
#[test]
fn cuda_decode_attn_split_fused_bitwise() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let (nh, nk, hd) = (16usize, 8usize, 128usize);
    let nkt = nk * hd;
    let dim = nh * hd;
    let scale = (hd as f32).sqrt().recip();
    let row_bytes = nkt * 2;
    let q8_bytes = (dim / 32) * 40;
    let nkvs = [1usize, 5, 32, 33, 128, 257, 1920];
    let hybrid_nkv = crate::cuda::H4W_MIN_NKV;
    let max_nkv = hybrid_nkv.max(*nkvs.last().unwrap());
    let rows = max_nkv * nkt;

    let q = gen_acts(dim, 0x1228);
    let mk_kv = |seed: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * 2);
        for i in 0..rows {
            let v = ((i as f32 * 0.37 + seed).sin()) * 1.5;
            out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        out
    };
    let k_host = mk_kv(0.1);
    let v_host = mk_kv(0.9);

    let dq = dev_alloc(dim * 4);
    let dk = dev_alloc(row_bytes * max_nkv);
    let dv = dev_alloc(row_bytes * max_nkv);
    let dpos = dev_alloc(4);
    let o_pair = dev_alloc(dim * 4);
    let o_fused = dev_alloc(dim * 4);
    h2d_f32(dq, &q);
    let copy_h2d = |dst: *mut std::ffi::c_void, bytes: &[u8]| {
        let err = unsafe {
            cudaMemcpy(
                dst,
                bytes.as_ptr() as *const std::ffi::c_void,
                bytes.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        assert_eq!(err, 0, "cudaMemcpy H2D failed");
    };
    copy_h2d(dk, &k_host);
    copy_h2d(dv, &v_host);

    let base_cfg = crate::config::get().clone();
    let cfg_pair = crate::config::EngineConfig {
        no_attn_fuse: true,
        ..base_cfg.clone()
    };
    let cfg_fused = crate::config::EngineConfig {
        no_attn_fuse: false,
        ..base_cfg
    };
    let causal = AttnWindow::Causal.code();

    for &nkv in &nkvs {
        h2d_f32(dpos, &[f32::from_bits((nkv - 1) as u32)]);
        crate::testfail::reset_checked();
        crate::config::with_config(cfg_pair.clone(), || {
            st.gqa_attn_split_quant(
                dq,
                dk,
                dv,
                o_pair,
                dpos,
                causal,
                nh,
                nk,
                hd,
                scale,
                KV_LAYOUT_F16,
                row_bytes,
                ATTN_REGIME_INCUMBENT,
            );
        });
        let err = unsafe { cudaStreamSynchronize(st.stream()) };
        assert_eq!(err, 0, "nkv={nkv}: pair synchronize failed");
        let q8_pair = read_q8(st, q8_bytes);
        let host_pair = d2h_f32(o_pair, dim);
        assert_eq!(
            crate::testfail::checked("cuda_attn_split_fused"),
            0,
            "nkv={nkv}: the no_attn_fuse arm took the fused launch"
        );

        crate::testfail::reset_checked();
        crate::config::with_config(cfg_fused.clone(), || {
            st.gqa_attn_split_quant(
                dq,
                dk,
                dv,
                o_fused,
                dpos,
                causal,
                nh,
                nk,
                hd,
                scale,
                KV_LAYOUT_F16,
                row_bytes,
                ATTN_REGIME_INCUMBENT,
            );
        });
        let err = unsafe { cudaStreamSynchronize(st.stream()) };
        assert_eq!(err, 0, "nkv={nkv}: fused synchronize failed");
        let q8_fused = read_q8(st, q8_bytes);
        let host_fused = d2h_f32(o_fused, dim);
        assert!(
            crate::testfail::checked("cuda_attn_split_fused") > 0,
            "nkv={nkv}: the incumbent arm did not take the fused launch"
        );
        assert!(
            bits_eq(&host_pair, &host_fused),
            "nkv={nkv}: fused attention o not bit-identical to the pair"
        );
        assert_eq!(
            q8_pair, q8_fused,
            "nkv={nkv}: fused attention pad40 q8 bytes differ from the pair"
        );
        assert!(
            host_pair.iter().any(|x| *x != 0.0),
            "nkv={nkv}: the reference attention output is all zero"
        );
        assert!(
            q8_pair.iter().any(|b| *b != 0),
            "nkv={nkv}: the reference pad40 plane is all zero"
        );
    }

    // Unknown nkv (dual) must stay on the pair even with the fused path
    // admitted. At nkv = 5 the hybrid partial self-gates, so the dual output is
    // the incumbent pair's output.
    h2d_f32(dpos, &[f32::from_bits(4)]);
    crate::testfail::reset_checked();
    crate::config::with_config(cfg_fused.clone(), || {
        st.gqa_attn_split_quant(
            dq,
            dk,
            dv,
            o_fused,
            dpos,
            causal,
            nh,
            nk,
            hd,
            scale,
            KV_LAYOUT_F16,
            row_bytes,
            ATTN_REGIME_DUAL,
        );
    });
    let err = unsafe { cudaStreamSynchronize(st.stream()) };
    assert_eq!(err, 0, "dual synchronize failed");
    assert_eq!(
        crate::testfail::checked("cuda_attn_split_fused"),
        0,
        "the dual/unknown-nkv arm took the fused launch"
    );
    let q8_dual = read_q8(st, q8_bytes);
    let host_dual = d2h_f32(o_fused, dim);

    crate::config::with_config(cfg_pair.clone(), || {
        st.gqa_attn_split_quant(
            dq,
            dk,
            dv,
            o_pair,
            dpos,
            causal,
            nh,
            nk,
            hd,
            scale,
            KV_LAYOUT_F16,
            row_bytes,
            ATTN_REGIME_INCUMBENT,
        );
    });
    let err = unsafe { cudaStreamSynchronize(st.stream()) };
    assert_eq!(err, 0, "pair rerun synchronize failed");
    let host_pair = d2h_f32(o_pair, dim);
    assert!(
        bits_eq(&host_pair, &host_dual),
        "the dual launch diverged from the incumbent pair at nkv=5"
    );
    assert_eq!(
        read_q8(st, q8_bytes),
        q8_dual,
        "the dual launch pad40 q8 bytes diverged from the incumbent pair at nkv=5"
    );

    // The hybrid regime must not take the fused launch, even with the fused
    // path admitted. nkv = H4W_MIN_NKV is the first hybrid span.
    h2d_f32(dpos, &[f32::from_bits((hybrid_nkv - 1) as u32)]);
    crate::testfail::reset_checked();
    crate::config::with_config(cfg_fused.clone(), || {
        st.gqa_attn_split_quant(
            dq,
            dk,
            dv,
            o_fused,
            dpos,
            causal,
            nh,
            nk,
            hd,
            scale,
            KV_LAYOUT_F16,
            row_bytes,
            ATTN_REGIME_HYBRID,
        );
    });
    let err = unsafe { cudaStreamSynchronize(st.stream()) };
    assert_eq!(err, 0, "hybrid synchronize failed");
    assert_eq!(
        crate::testfail::checked("cuda_attn_split_fused"),
        0,
        "the hybrid arm took the fused launch"
    );

    for ptr in [dq, dk, dv, dpos, o_pair, o_fused] {
        let err = unsafe { cudaFree(ptr) };
        assert_eq!(err, 0, "cudaFree failed");
    }
}

/// #1189: the decode residual-add + rms_norm_quant_pad40 fusion
/// (`add_rms_norm_quant_pad40`) must be bit-identical to the unfused pair
/// (`add_f32` + `rms_norm_quant_pad40`) at every supported hidden size — the
/// residual sum `h`, the normed rows `y`, and the pad40 q8_0 plane — through
/// the MmqCache path (and the plane must be recorded against `y`), and its
/// no-q8 form (`MINFER_NO_DECODE_A_FUSE` shape) must still write `h`/`y`
/// bitwise and leave the cache empty so the following matmul re-quantizes.
/// Also covers the independent-raster multi-row launcher path (n = 3).
#[test]
fn cuda_add_rms_norm_quant_pad40_fused_bitwise() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let eps = 1e-5f32;
    let od = 32usize;
    let dims = [
        64usize, 96, 896, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120,
    ];

    for &d in &dims {
        let nb = d / 32;
        // synthetic q8_0 weights (od x d): f16 scale + 32 signed bytes per block
        let mut w = Vec::with_capacity(od * nb * 34);
        for r in 0..od {
            for b in 0..nb {
                let sc = 0.01f32 + 0.001 * ((r + b) % 7) as f32;
                w.extend_from_slice(&half::f16::from_f32(sc).to_le_bytes());
                for j in 0..32usize {
                    let q = ((r * 37 + b * 11 + j * 5) % 251) as i32 - 125;
                    w.push(q as i8 as u8);
                }
            }
        }
        let name = format!("arnq_parity_w_{d}");
        st.register_weight(&name, &w);
        let wptr = st.get_weight_ptr(&name).expect("weight registered");

        let a = gen_acts(d, 0x1189 ^ (d as u64));
        let bv = gen_acts(d, 0x1189_0001 ^ (d as u64));
        let wrow: Vec<f32> = (0..d).map(|i| 0.5 + 0.001 * (i % 17) as f32).collect();
        let da = dev_alloc(d * 4);
        let db = dev_alloc(d * 4);
        let dw = dev_alloc(d * 4);
        h2d_f32(da, &a);
        h2d_f32(db, &bv);
        h2d_f32(dw, &wrow);
        let dh_a = dev_alloc(d * 4);
        let dh_b = dev_alloc(d * 4);
        let dy_a = dev_alloc(d * 4);
        let dy_b = dev_alloc(d * 4);
        let do_a = dev_alloc(od * 4);
        let do_b = dev_alloc(od * 4);

        // path A (unfused): add_f32 + rms_norm_quant_pad40, then the decode
        // matmul hits the recorded plane.
        st.clear_mmq_cache();
        st.add_f32(da, db, dh_a, d);
        st.rms_norm_quant_on_gpu(dh_a, dw, dy_a, d, 1, eps);
        st.q8_0_decode_mmvq(wptr, dy_a, do_a, od, d, 1);
        let q8_a = read_q8(st, nb * 40);

        // path B (fused): one launch writes h, y and records the plane against y.
        st.clear_mmq_cache();
        st.add_rms_norm_quant_on_gpu(da, db, dw, dh_b, dy_b, d, 1, eps, true);
        let recorded = st.mmq_cache.lock().unwrap().values().any(|c| {
            c.active
                && !c.transposed
                && !c.dead_write
                && c.key == (dy_b as usize, 1, d)
                && c.q8 != 0
        });
        assert!(
            recorded,
            "d={d}: fused add+rms producer did not record the pad40 plane against its y pointer"
        );
        st.q8_0_decode_mmvq(wptr, dy_b, do_b, od, d, 1);
        let q8_b = read_q8(st, nb * 40);

        let h_a = d2h_f32(dh_a, d);
        let h_b = d2h_f32(dh_b, d);
        let y_a = d2h_f32(dy_a, d);
        let y_b = d2h_f32(dy_b, d);
        assert!(
            bits_eq(&h_a, &h_b),
            "d={d}: fused residual h not bit-identical"
        );
        assert!(bits_eq(&y_a, &y_b), "d={d}: fused rms y not bit-identical");
        for blk in 0..nb {
            let off = blk * 40;
            assert_eq!(
                &q8_a[off..off + 2],
                &q8_b[off..off + 2],
                "d={d} block {blk}: fused pad40 f16 scale differs"
            );
            assert_eq!(
                &q8_a[off + 4..off + 40],
                &q8_b[off + 4..off + 40],
                "d={d} block {blk}: fused pad40 payload/sum differs"
            );
        }
        let o_a = d2h_f32(do_a, od);
        let o_b = d2h_f32(do_b, od);
        assert!(
            bits_eq(&o_a, &o_b),
            "d={d}: q8_0 MMVQ output diverged (fused path)"
        );

        // path C: quant disabled (the MINFER_NO_DECODE_A_FUSE shape) — h/y
        // bits still match, nothing is recorded, and the matmul's standalone
        // quantize produces the same bytes and result.
        st.clear_mmq_cache();
        st.add_rms_norm_quant_on_gpu(da, db, dw, dh_b, dy_b, d, 1, eps, false);
        let recorded_c = st.mmq_cache.lock().unwrap().values().any(|c| c.active);
        assert!(
            !recorded_c,
            "d={d}: no-quant fused producer must not record a pad40 plane"
        );
        let h_c = d2h_f32(dh_b, d);
        let y_c = d2h_f32(dy_b, d);
        assert!(
            bits_eq(&h_a, &h_c),
            "d={d}: no-quant fused residual h not bit-identical"
        );
        assert!(
            bits_eq(&y_a, &y_c),
            "d={d}: no-quant fused rms y not bit-identical"
        );
        st.q8_0_decode_mmvq(wptr, dy_b, do_b, od, d, 1);
        let q8_c = read_q8(st, nb * 40);
        for blk in 0..nb {
            let off = blk * 40;
            assert_eq!(
                &q8_a[off..off + 2],
                &q8_c[off..off + 2],
                "d={d} block {blk}: no-quant path standalone pad40 f16 scale differs"
            );
            assert_eq!(
                &q8_a[off + 4..off + 40],
                &q8_c[off + 4..off + 40],
                "d={d} block {blk}: no-quant path standalone pad40 payload/sum differs"
            );
        }
        let o_c = d2h_f32(do_b, od);
        assert!(
            bits_eq(&o_a, &o_c),
            "d={d}: q8_0 MMVQ output diverged (no-quant fused path)"
        );

        for p in [da, db, dw, dh_a, dh_b, dy_a, dy_b, do_a, do_b] {
            let err = unsafe { cudaFree(p) };
            assert_eq!(err, 0, "cudaFree failed");
        }
    }

    // Multi-row launcher path: h and y are independent rasters and the q8
    // plane is row-strided, compared against add_f32 + rms_norm_f32 + standalone
    // quantize_q8_0_pad40 (the #162 fixture drives n = 8).
    let (d, n) = (1024usize, 3usize);
    let nb = d / 32;
    let a = gen_acts(n * d, 0x1189_0002);
    let bv = gen_acts(n * d, 0x1189_0003);
    let wrow: Vec<f32> = (0..d).map(|i| 0.5 + 0.001 * (i % 17) as f32).collect();
    let da = dev_alloc(n * d * 4);
    let db = dev_alloc(n * d * 4);
    let dw = dev_alloc(d * 4);
    h2d_f32(da, &a);
    h2d_f32(db, &bv);
    h2d_f32(dw, &wrow);
    let dh_a = dev_alloc(n * d * 4);
    let dh_b = dev_alloc(n * d * 4);
    let dy_a = dev_alloc(n * d * 4);
    let dy_b = dev_alloc(n * d * 4);
    let dq_a = dev_alloc(n * nb * 40);
    let dq_b = dev_alloc(n * nb * 40);
    let stream = st.stream();
    st.add_f32(da, db, dh_a, n * d);
    st.rms_norm(dh_a, Some(dw), dy_a, d, n, eps);
    unsafe {
        launch_quantize_q8_0_pad40(
            dy_a as *const f32,
            dq_a as *mut u8,
            d as i32,
            n as i32,
            stream,
            0,
        );
        launch_add_rms_norm_quant_pad40(
            da as *const f32,
            db as *const f32,
            dw as *const f32,
            dh_b as *mut f32,
            dy_b as *mut f32,
            dq_b as *mut u8,
            d as i32,
            eps,
            n as i32,
            stream,
        );
    }
    let err = unsafe { cudaStreamSynchronize(stream) };
    assert_eq!(err, 0, "cudaStreamSynchronize failed");
    assert!(
        bits_eq(&d2h_f32(dh_a, n * d), &d2h_f32(dh_b, n * d)),
        "n={n}, d={d}: multi-row fused residual h not bit-identical"
    );
    assert!(
        bits_eq(&d2h_f32(dy_a, n * d), &d2h_f32(dy_b, n * d)),
        "n={n}, d={d}: multi-row fused rms y not bit-identical"
    );
    let qa = d2h_u8(dq_a, n * nb * 40);
    let qb = d2h_u8(dq_b, n * nb * 40);
    for blk in 0..n * nb {
        let off = blk * 40;
        assert_eq!(
            &qa[off..off + 2],
            &qb[off..off + 2],
            "n={n}, d={d}, block {blk}: multi-row fused pad40 f16 scale differs"
        );
        assert_eq!(
            &qa[off + 4..off + 40],
            &qb[off + 4..off + 40],
            "n={n}, d={d}, block {blk}: multi-row fused pad40 payload/sum differs"
        );
    }
    for p in [da, db, dw, dh_a, dh_b, dy_a, dy_b, dq_a, dq_b] {
        let err = unsafe { cudaFree(p) };
        assert_eq!(err, 0, "cudaFree failed");
    }
}

/// #1225: the Q8_0 p32 split plane is a pure layout sibling of the raw plane
/// (the same 32-byte payload and `d`, only split into two aligned planes). The
/// fused concat weights now take it at the Qwen3-8B decode widths, so pin the
/// kernel-level byte equality at `id = 4096` (attention/FFN widths) and
/// `id = 12288` (the 8B `ffn_down` width).
#[test]
fn cuda_q8_0_p32_is_bitwise_equal_to_raw() {
    let Some(st) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let od = 16usize;
    for id in [4096usize, 12288] {
        let nb = id / 32;
        let mut w = Vec::with_capacity(od * nb * 34);
        for r in 0..od {
            for b in 0..nb {
                let sc = 0.01f32 + 0.001 * ((r + b) % 7) as f32;
                w.extend_from_slice(&half::f16::from_f32(sc).to_le_bytes());
                for j in 0..32usize {
                    let q = ((r * 37 + b * 11 + j * 5) % 251) as i32 - 125;
                    w.push(q as i8 as u8);
                }
            }
        }
        let name = format!("q1225_p32_{id}");
        st.register_weight(&name, &w);
        st.register_weight_q80_p32(&name, &w, od, id);
        let wptr = st.get_weight_ptr(&name).expect("raw weight");
        let (pp, pd) = st
            .q80_p32_planes(wptr as usize)
            .expect("p32 planes must register for the 8B decode widths");
        let (x, out_raw, out_p32) = (dev_alloc(id * 4), dev_alloc(od * 4), dev_alloc(od * 4));
        h2d_f32(x, &gen_acts(id, 0x1225_0000 + id as u64));
        st.q8_0_decode_mmvq(wptr, x, out_raw, od, id, 1);
        st.q8_0_p32_decode_mmvq(pp, pd, x, out_p32, od, id, 1);
        let err = unsafe { cudaStreamSynchronize(st.stream()) };
        assert_eq!(err, 0, "id={id}: cudaStreamSynchronize failed");
        assert!(
            bits_eq(&d2h_f32(out_raw, od), &d2h_f32(out_p32, od)),
            "id={id}: q8_0 p32 output must be bit-identical to the raw kernel"
        );
        for p in [x, out_raw, out_p32] {
            let err = unsafe { cudaFree(p) };
            assert_eq!(err, 0, "id={id}: cudaFree failed");
        }
    }
}
