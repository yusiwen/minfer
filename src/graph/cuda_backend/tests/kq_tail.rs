//! #1124: partial-superblock tail masks for the f32-activation K-quant matmuls.
//!
//! `q4_k_f32_matmul`, `q6_k_f32_matmul` and `q6_k_f32_matmul_padded` assume
//! whole 256-element super-blocks. Dispatch accepts `id % 32 == 0`, so the
//! partial-tail ids 192/224/288/1984 previously read activations past `id`.
//! The kernels now branch to `*_tail` siblings when `id % 256 != 0`; the full
//! super-block kernels keep their original unbranched fast paths (SASS-identical
//! to the pre-#1124 kernels). These tests pin both sides:
//!
//! - direct launcher calls over Q4_K and Q6_K raw + padded, for every partial
//!   id, over exact-size and sentinel-padded activation buffers, against an
//!   independent f64 reference (plus a full-superblock `id = 256` control);
//! - the below-gate graph-dispatch arm on shapes where the f32 kernel is really
//!   selected: Q4_K only ids below `q4k_decode_min_id()` (192/224 on GB10; all
//!   four on A2000-class tiers), and Q6_K raw + padded at `od = 32`, where
//!   `od * id < 100_000` keeps all four ids on the f32 arm on every box.
//!
//! Sentinel values sit immediately past the valid activations, so an unmasked
//! kernel would both read garbage and produce a result far outside tolerance.
//! The exact-size buffers are what `compute-sanitizer --tool memcheck` checks
//! for out-of-bounds reads.

use super::mmvq_gate::{
    dequant_q4k, dequant_q6k, gen_q4k, gen_q6k, gen_xs, graph_mmvq, q8_ref, rel_errors,
};
use super::*;

const Q6_RAW_BLOCK: usize = 210;
const Q6_PAD_BLOCK: usize = 224;
const SENTINEL: f32 = 1234.5;
const TAIL_TOL: f64 = 2e-4;

#[derive(Clone, Copy)]
enum F32Kernel {
    Q4K,
    Q6KRaw,
    Q6KPadded,
}

struct DevBuf {
    ptr: *mut std::ffi::c_void,
}

impl DevBuf {
    fn new(name: &str, bytes: usize) -> Self {
        let ptr = crate::cuda::CudaState::cuda_malloc(bytes.max(4));
        assert!(!ptr.is_null(), "{name}: cudaMalloc({bytes}) failed");
        Self { ptr }
    }

    fn upload_bytes(&self, state: &crate::cuda::CudaState, bytes: &[u8]) {
        state.copy_to_device(bytes, self.ptr);
    }

    fn upload_f32(&self, state: &crate::cuda::CudaState, data: &[f32]) {
        // f32 slice viewed as bytes for the blocking H2D copy.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        state.copy_to_device(bytes, self.ptr);
    }

    fn download_f32(&self, state: &crate::cuda::CudaState, count: usize) -> Vec<f32> {
        let mut bytes = vec![0u8; count * 4];
        state.copy_from_device(self.ptr, &mut bytes);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        crate::cuda::CudaState::cuda_free(self.ptr);
    }
}

/// Repack raw Q6_K rows (`nbe * 210` B) into the padded 224-byte-slot layout
/// that `q6_k_f32_matmul_padded` / `_tail` read.
fn pad_q6k(raw: &[u8], od: usize, id: usize) -> Vec<u8> {
    let nbe = id.div_ceil(256);
    assert_eq!(raw.len(), od * nbe * Q6_RAW_BLOCK);
    let mut out = vec![0u8; od * nbe * Q6_PAD_BLOCK];
    for r in 0..od {
        for ib in 0..nbe {
            let src = (r * nbe + ib) * Q6_RAW_BLOCK;
            let dst = (r * nbe + ib) * Q6_PAD_BLOCK;
            out[dst..dst + Q6_RAW_BLOCK].copy_from_slice(&raw[src..src + Q6_RAW_BLOCK]);
        }
    }
    out
}

/// Independent f64 reference: dequantized weights dotted with f32 activations,
/// accumulated in f64 in the kernel's token-major output layout `[nt][od]`.
fn dot_ref_f64(wd: &[f32], acts: &[f32], od: usize, id: usize, nt: usize) -> Vec<f32> {
    let mut out = vec![0f32; od * nt];
    for t in 0..nt {
        for r in 0..od {
            let mut acc = 0f64;
            for i in 0..id {
                acc += wd[r * id + i] as f64 * acts[t * id + i] as f64;
            }
            out[t * od + r] = acc as f32;
        }
    }
    out
}

fn max_rel_error(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let max_abs = got
        .iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - *w as f64).abs())
        .fold(0f64, f64::max);
    let scale = want.iter().fold(1e-9f64, |m, v| m.max((*v as f64).abs()));
    (max_abs, max_abs / scale)
}

/// One direct launcher call. `extra_elems > 0` appends `SENTINEL` values after
/// the valid activations (inside the allocation) to catch unmasked reads.
#[allow(clippy::too_many_arguments)]
fn run_direct(
    state: &crate::cuda::CudaState,
    kind: F32Kernel,
    weight_bytes: &[u8],
    acts: &[f32],
    od: usize,
    id: usize,
    nt: usize,
    extra_elems: usize,
) -> Vec<f32> {
    let wbuf = DevBuf::new("weights", weight_bytes.len());
    wbuf.upload_bytes(state, weight_bytes);

    let mut act_host = acts.to_vec();
    act_host.extend((0..extra_elems).map(|i| if i % 2 == 0 { SENTINEL } else { -SENTINEL }));
    let abuf = DevBuf::new("acts", act_host.len() * 4);
    abuf.upload_f32(state, &act_host);
    let obuf = DevBuf::new("out", od * nt * 4);

    unsafe {
        let w = wbuf.ptr as *const u8;
        let x = abuf.ptr as *const f32;
        let o = obuf.ptr as *mut f32;
        let stream = state.stream();
        match kind {
            F32Kernel::Q4K => crate::cuda::launch_q4_k_f32_matmul(
                w, x, o, od as i32, id as i32, nt as i32, stream,
            ),
            F32Kernel::Q6KRaw => crate::cuda::launch_q6_k_f32_matmul(
                w, x, o, od as i32, id as i32, nt as i32, stream,
            ),
            F32Kernel::Q6KPadded => crate::cuda::launch_q6_k_f32_matmul_padded(
                w, x, o, od as i32, id as i32, nt as i32, stream,
            ),
        }
    }
    state.sync();
    obuf.download_f32(state, od * nt)
}

/// Below-gate graph dispatch must select the f32 kernel and match the f32
/// reference; when the q8-activation reference is separable, the output must be
/// on the f32 side (the MMVQ arm has the q8 rounding error).
fn assert_below_gate_f32_arm(name: &str, got: &[f32], wf: &[f32], wq: &[f32]) {
    let (ef, eq, sep) = rel_errors(got, wf, wq);
    println!("[kq-tail] {name}: err_f32={ef:.3e} err_q8={eq:.3e} separation={sep:.3e}");
    assert!(
        ef <= TAIL_TOL,
        "{name}: expected the f32 arm (err vs f32 ref {ef:.3e} > tol {TAIL_TOL:.1e})"
    );
    if sep > TAIL_TOL {
        assert!(
            eq >= sep * 0.5,
            "{name}: got is unexpectedly close to the q8 reference (err {eq:.3e}, separation {sep:.3e})"
        );
    }
}

#[test]
fn cuda_kq_f32_tail_masks_match_f64_reference() {
    let Some(state) = device() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();

    let partial_ids = [192usize, 224, 288, 1984];
    let full_id = 256usize;
    let od = 8usize;
    let mut worst = (0f64, String::new());

    for &id in partial_ids.iter().chain(std::iter::once(&full_id)) {
        // id = 256 is the full-superblock control: it exercises the original
        // launcher branch, not the tail sibling.
        let q4k = gen_q4k(od, id, 0x4A00 + id as u64);
        let q6k = gen_q6k(od, id, 0x6A00 + id as u64);
        let q6k_padded = pad_q6k(&q6k, od, id);
        let wd4 = dequant_q4k(&q4k, od, id);
        let wd6 = dequant_q6k(&q6k, od, id);

        for &nt in &[1usize, 3usize] {
            let xs = gen_xs(id * nt, 0x11 + id as u64 + nt as u64 * 7);
            let r4 = dot_ref_f64(&wd4, &xs, od, id, nt);
            let r6 = dot_ref_f64(&wd6, &xs, od, id, nt);
            let cases: [(&str, F32Kernel, &[u8], &[f32]); 3] = [
                ("q4_K raw", F32Kernel::Q4K, &q4k, &r4),
                ("q6_K raw", F32Kernel::Q6KRaw, &q6k, &r6),
                ("q6_K padded", F32Kernel::Q6KPadded, &q6k_padded, &r6),
            ];
            for (label, kind, wbytes, want) in cases {
                for (mode, extra) in [("exact", 0usize), ("sentinel", 32usize)] {
                    let got = run_direct(&state, kind, wbytes, &xs, od, id, nt, extra);
                    let (abs, rel) = max_rel_error(&got, want);
                    println!(
                        "[kq-tail] {label} id={id} nt={nt} acts={mode}: max_abs={abs:.3e} rel={rel:.3e}"
                    );
                    if rel > worst.0 {
                        worst = (rel, format!("{label} id={id} nt={nt} {mode}"));
                    }
                    assert!(
                        rel <= TAIL_TOL,
                        "{label} id={id} nt={nt} acts={mode}: rel err {rel:.3e} > {TAIL_TOL:.1e}"
                    );
                }
            }
        }
    }
    println!(
        "[kq-tail] direct tail masks: worst rel err {:.3e} ({})",
        worst.0, worst.1
    );
}

#[test]
fn cuda_kq_f32_tail_graph_dispatch_below_gate() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();

    // ── Q4_K: nt == 1 f32 arm only below the device-tier id floor ──────
    let floor = cb.state.q4k_decode_min_id();
    let mut q4k_arms = 0usize;
    for &id in &[192usize, 224, 288, 1984] {
        if id >= floor {
            println!(
                "[kq-tail] graph q4_K id={id}: not the f32 arm on this device (floor {floor})"
            );
            continue;
        }
        let od = 8usize;
        let name = format!("kqtail_q4k_{id}");
        let wb = gen_q4k(od, id, 0x4B01 + id as u64);
        let xs = gen_xs(id, 0xB1 + id as u64);
        let got = graph_mmvq(&mut cb, &name, TensorType::Q4_K, &wb, od, id, 1, false, &xs);
        let wd = dequant_q4k(&wb, od, id);
        let wf = dot_ref_f64(&wd, &xs, od, id, 1);
        let wq = dot_ref_f64(&wd, &q8_ref(&xs), od, id, 1);
        assert_below_gate_f32_arm(
            &format!("q4_K graph id={id} (floor {floor})"),
            &got,
            &wf,
            &wq,
        );
        q4k_arms += 1;
    }
    // The tier table has only two Q4_K floors: 256 (GB10: 192/224 run) and
    // 2048 (A2000-class and every other tier: all four run).
    let expected_q4k_arms = if floor < 256 {
        0
    } else {
        [192usize, 224, 288, 1984]
            .iter()
            .filter(|id| **id < floor)
            .count()
    };
    assert_eq!(
        q4k_arms, expected_q4k_arms,
        "unexpected Q4_K below-gate arm count (floor {floor})"
    );
    assert!(q4k_arms >= 2, "ids 192/224 are below every Q4_K floor");

    // ── Q6_K: od = 32 keeps od * id < 100_000 for all four ids ──────────
    let od = 32usize;
    for padded in [false, true] {
        for &id in &[192usize, 224, 288, 1984] {
            let odid = od * id;
            assert!(
                odid < crate::cuda::CudaState::Q6K_DECODE_MIN_ODID,
                "od={od} id={id} od*id={odid} would leave the f32 arm"
            );
            let tag = if padded { "padded" } else { "raw" };
            let name = format!("kqtail_q6k_{tag}_{id}");
            let wb = gen_q6k(od, id, 0x6B01 + id as u64 + padded as u64 * 1000);
            let xs = gen_xs(id, 0xB2 + id as u64);
            let got = graph_mmvq(
                &mut cb,
                &name,
                TensorType::Q6_K,
                &wb,
                od,
                id,
                1,
                padded,
                &xs,
            );
            let wd = dequant_q6k(&wb, od, id);
            let wf = dot_ref_f64(&wd, &xs, od, id, 1);
            let wq = dot_ref_f64(&wd, &q8_ref(&xs), od, id, 1);
            assert_below_gate_f32_arm(
                &format!("q6_K {tag} graph id={id} (od*id={odid})"),
                &got,
                &wf,
                &wq,
            );
        }
    }
}
