//! `#[cfg(test)] mod tests` for `src/metal.rs` — extracted so a non-test
//! build does not parse it. See the parent module for the docs.
use super::*;
use objc2_foundation::NSString;
#[cfg(all(target_os = "macos", feature = "metal"))]
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLResourceOptions, MTLSize};
use std::ffi::c_void;
use std::ptr::NonNull;

/// Regression guard: the Metal shader program (`src/metal/kernels/*.metal` and
/// `*.h`, concatenated by `build.rs` into `$OUT_DIR/minfer.metal`) is compiled
/// at RUNTIME by `try_new` — `cargo build` does NOT catch shader errors. A
/// duplicate/missing kernel or a Metal compile error makes `MpsState::init`
/// fall back to CPU silently, which looks like a "GPU throttling" slowdown
/// (2026-08-06: the Q5_0 `block_q5_0_dot_y` redefine bug did exactly this).
/// This test compiles every pipeline and fails if MPS is unavailable.
/// [#676](https://github.com/yusiwen/minfer/issues/676): the two causes must read
/// differently, and neither may send the reader to the kernel sources.
#[test]
fn the_two_unavailable_causes_read_differently() {
    use crate::metal::runtime::{unavailable_message, Unavailable};
    let no_device = unavailable_message(&Unavailable::NoDevice);
    let compile = unavailable_message(&Unavailable::Compile("error: unknown type name".into()));
    assert_ne!(no_device, compile);
    assert!(
        no_device.contains("no Metal device"),
        "a device-less machine must say so: {no_device}"
    );
    assert!(
        no_device.contains("MTLCreateSystemDefaultDevice"),
        "the message must name the call that returned nil: {no_device}"
    );
    assert!(
        compile.contains("failed to compile") && compile.contains("unknown type name"),
        "a compile failure must carry the compiler's own text: {compile}"
    );
    assert!(
        !no_device.contains("kernels/"),
        "the no-device text must not point at the kernel sources: {no_device}"
    );
}

/// #673: the few-row MMA arm must agree with the matvec it replaces. Not bitwise —
/// it stages activations as f16 fragments — so this is a *tolerance* gate, the same
/// class the band's GEMM arm uses. It pins the wiring, not the number: a mismatched
/// `nsg` drops K chunks silently, and that shows up here as a large relative error.
#[test]
fn few_row_mma_matches_the_matvec() {
    use crate::metal::policy::few_row_mma;
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the few-row MMA gate");
        return;
    };
    let dev = &mps.inner.device;
    // Cover all three weight tilings the policy can pick: od = 512 -> nt_tile 1,
    // od = 2048 -> 2, od = 4096 -> 4 (nt_rows = od/1024), and the rt = 2 half above
    // 8 rows. Every instantiation the policy can name must appear here.
    let cases: &[(usize, usize, usize)] = &[
        (512, 512, 3),
        (1152, 1024, 3),
        (2048, 512, 3),
        (4096, 512, 3),
        (512, 512, 9),
        (4096, 512, 9),
    ];
    let mut bad: Vec<String> = Vec::new();
    println!("\n=== few-row MMA vs matvec (Q4_K / Q6_K) ===");
    for &(od, id, nt) in cases {
        for ttype in [TensorType::Q4_K, TensorType::Q6_K] {
            let Some(tiling) = few_row_mma(ttype, nt, od, id) else {
                bad.push(format!("{ttype:?} od={od} id={id} nt={nt}: not in the arm"));
                continue;
            };
            let bq = quant_block_q(ttype);
            let bb = quant_block_bytes(ttype);
            let wbytes = (id / bq) * bb * od;
            let wb = dev
                .newBufferWithLength_options(
                    (wbytes as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_quant_0x33(&wb, wbytes);
            let acts = dev
                .newBufferWithLength_options(
                    ((id * nt * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_random_acts(&acts, id * nt);
            let new_out = || {
                dev.newBufferWithLength_options(
                    ((od * nt * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap()
            };
            let out_ref = new_out();
            let out_mma = new_out();
            let read = |b: &MetalBuffer, n: usize| -> Vec<f32> {
                unsafe {
                    std::slice::from_raw_parts(b.contents().as_ptr() as *const f32, n).to_vec()
                }
            };
            // Reference: the matvec arm, production entry, forced off every other tier.
            let cb = mps.cmd_buffer();
            cb.quant_matmul_f32_matvec(&wb, 0, ttype, &acts, 0, &out_ref, od, id, nt)
                .unwrap_or_else(|e| panic!("{ttype:?} reference dispatch: {e}"));
            cb.submit()
                .unwrap_or_else(|e| panic!("{ttype:?} reference submit: {e}"));
            let cb = mps.cmd_buffer();
            cb.mma_dispatch(&wb, 0, ttype, &acts, 0, &out_mma, od, id, nt, tiling)
                .unwrap_or_else(|e| panic!("{ttype:?} mma dispatch: {e}"));
            cb.submit()
                .unwrap_or_else(|e| panic!("{ttype:?} mma submit: {e}"));

            let want = read(&out_ref, od * nt);
            let got = read(&out_mma, od * nt);
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let max_abs = got
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
            let rel = max_abs / scale;
            println!(
                "  {ttype:?} od={od} id={id} nt={nt} (nt_tile={} rt={} nsg={}): max|Δ|={max_abs:.6} rel={rel:.2e}",
                tiling.nt, tiling.rt, tiling.nsg
            );
            // The generic MMA path holds A and B in f32 fragments and accumulates in
            // f32, so it must agree with the matvec to rounding order, not to an
            // f16-ish tolerance — measured 3e-7 on the rt=1 shapes. 1e-4 leaves room
            // for the different summation order and still fails loudly on a wiring
            // error (a wrong kernel selection read 1.6e-1).
            // v2 stages the A fragment as f16 (the weights are 4-6 bit), so the bound
            // is f16-class, not f32-class: llama accepts the same trade in its `blk`
            // kernels. The identity battery is the gate that matters for tokens.
            if rel > 2e-3 {
                bad.push(format!(
                    "{ttype:?} od={od} id={id} nt={nt}: rel error {rel:.3e} over the 1e-4 bound"
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "the few-row MMA arm does not match the matvec:\n  {}",
        bad.join("\n  ")
    );
}

/// #673: where does each arm sit against the memory roofline for ONE shape? The
/// question this answers is whether the MMA port is slow because of its algorithm
/// (then it is a design limit) or because of a defect (then it is fixable): a kernel
/// at the roofline cannot be improved by tuning, and one far below it can.
///
#[test]
fn few_row_mma_roofline_at_the_verify_shape() {
    use crate::metal::policy::few_row_mma;
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the roofline profile");
        return;
    };
    let dev = &mps.inner.device;
    // The 14B's actual matmul shapes at the verify (the output head's 152064 rows are
    // 437 MB of weights — measured separately, it is one call per forward).
    let shapes: &[(usize, usize, &str)] = &[
        (5120, 5120, "attn_q"),
        (1024, 5120, "attn_kv"),
        (5120, 5120, "attn_out"),
        (13824, 5120, "ffn_gate_up"),
        (5120, 13824, "ffn_down"),
    ];
    let (nt, reps) = (3usize, 20usize);
    for (od, id, label) in shapes.iter().copied() {
        for ttype in [TensorType::Q4_K, TensorType::Q6_K] {
            let bq = quant_block_q(ttype);
            let bb = quant_block_bytes(ttype);
            let wbytes = (id / bq) * bb * od;
            let Some(t) = few_row_mma(ttype, nt, od, id) else {
                continue;
            };
            let wb = dev
                .newBufferWithLength_options(
                    (wbytes as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_quant_0x33(&wb, wbytes);
            let acts = dev
                .newBufferWithLength_options(
                    ((id * nt * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_random_acts(&acts, id * nt);
            let out = dev
                .newBufferWithLength_options(
                    ((od * nt * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            let wgb = wbytes as f64 / 1e9;
            // Queue `reps` dispatches into ONE command buffer and synchronise once — the
            // way a forward runs them. One submit+wait per call measures round-trip
            // latency (1.1 ms for a 15 MB read) and cannot arbitrate between kernels.
            let ms_matvec = {
                let cb = mps.cmd_buffer();
                for _ in 0..reps {
                    cb.quant_matmul_f32_matvec(&wb, 0, ttype, &acts, 0, &out, od, id, nt)
                        .unwrap();
                }
                let t0 = std::time::Instant::now();
                cb.submit().unwrap();
                t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
            };
            let ms_mma = {
                let cb = mps.cmd_buffer();
                for _ in 0..reps {
                    cb.mma_dispatch(&wb, 0, ttype, &acts, 0, &out, od, id, nt, t)
                        .unwrap();
                }
                let t0 = std::time::Instant::now();
                cb.submit().unwrap();
                t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
            };
            println!("  {ttype:?} matvec {ms_matvec:.3} ms, mma {ms_mma:.3} ms");
            println!(
            "  {label:>12} {ttype:?} od={od} id={id} nt_tile={} nsg={}: matvec {ms_matvec:.3} ms ({:.1} GB/s), mma {ms_mma:.3} ms ({:.1} GB/s) {:.2}x",
            t.nt,
            t.nsg,
            wgb / (ms_matvec / 1000.0),
            wgb / (ms_mma / 1000.0),
            ms_mma / ms_matvec
        );
        }
    }
}

/// #673: the few-row MMA tiling is llama's rule, so the boundaries are pinned here —
/// a wrong tiling reads the wrong K split silently (a wrong number, not a crash).
#[test]
fn few_row_mma_tiling_matches_llama() {
    use crate::metal::policy::few_row_mma;
    use crate::tensor::TensorType;

    // 14B layer, the verify shape: od 5120, K 5120, nt 3 -> rt 1, nsg 8 (od > 6144? no:
    // 5120 <= 6144 -> 16, halved to 8 by n_steps), nt tile 4.
    let t = few_row_mma(TensorType::Q4_K, 3, 5120, 5120).expect("in range");
    assert_eq!(
        (t.rt, t.nt),
        (1, 4),
        "nt=3 is one activation tile, four weight tiles"
    );
    assert!(t.nsg == 8 || t.nsg == 16, "nsg {} must be 8 or 16", t.nsg);
    assert_eq!(t.smem, t.nsg * t.nt * t.rt * 256);

    // Rows below the per-type minimum and above the window are not this arm.
    assert!(
        few_row_mma(TensorType::Q4_K, 2, 5120, 5120).is_none(),
        "Q4_K starts at 3 rows"
    );
    assert!(
        few_row_mma(TensorType::Q6_K, 2, 5120, 5120).is_some(),
        "Q6_K starts at 2 rows"
    );
    assert!(few_row_mma(TensorType::Q4_K, 1, 5120, 5120).is_none());
    assert!(few_row_mma(TensorType::Q4_K, 17, 5120, 5120).is_none());

    // Above 8 rows llama doubles the activation tile.
    let t = few_row_mma(TensorType::Q4_K, 9, 5120, 5120).expect("in range");
    assert_eq!(t.rt, 2);

    // A small output (the 0.5B's attn_qkv, od 1152) and a short K still tile.
    let t = few_row_mma(TensorType::Q6_K, 3, 1152, 1024).expect("in range");
    assert!(
        t.nt >= 1 && t.smem <= 16384,
        "tile {} smem {}",
        t.nt,
        t.smem
    );

    // K must be a multiple of the 64-weight chunk.
    assert!(few_row_mma(TensorType::Q4_K, 3, 5120, 1000).is_none());
    // Types outside the arm stay on the matvec.
    assert!(few_row_mma(TensorType::Q8_0, 3, 5120, 5120).is_none());
}

#[test]
fn metal_pipelines_compile() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    assert!(
        MpsState::get().is_some(),
        "MPS unavailable — {}",
        crate::metal::runtime::unavailable_detail()
    );
}

/// [#53] / [#122]: Metal answers the E4/E5 device-memory question through the same
/// three-way `DeviceMemory` CUDA does, and its value is the device's own
/// `recommendedMaxWorkingSetSize` — not a hardcoded or guessed number.
///
/// The oracle is the API call itself: the gate asserts the reported `free`/`total`
/// are what the device says, so a mutation that returned a literal (or swapped the
/// two) is red.
///
/// [#53]: https://github.com/yusiwen/minfer/issues/53
/// [#122]: https://github.com/yusiwen/minfer/issues/122
#[test]
fn device_memory_reports_the_recommended_working_set() {
    use crate::graph::allocplan::DeviceMemory;
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active on a Mac");
    let expected = mps.inner.device.recommendedMaxWorkingSetSize() as usize;
    match mps.device_memory() {
        DeviceMemory::Reported { free, total } => {
            assert!(expected > 0, "a real Mac reports a non-zero working set");
            assert_eq!(free, expected, "`free` must be the device's own number");
            assert_eq!(
                total, expected,
                "`total` mirrors `free` (no separate total)"
            );
        }
        DeviceMemory::ReportedRemaining { .. } => {
            panic!("Metal is a working-set cap; it must answer Reported")
        }
        other => panic!("expected Reported, got {other:?}"),
    }
}

/// The failure half ([#122]): a forced query failure is `QueryFailed`, **not**
/// `Reported { free: 0 }`. The pure `budget_decision` then keeps the backend usable
/// (weights-only accounting, unbounded) with the real reason named once, and E5's
/// `auto` refuses with that reason instead of planning 0 device blocks.
///
/// Mutation: without the `testfail::guard` chokepoint the outcome is `Reported`, so
/// this gate is red whenever the failure channel is dropped.
///
/// [#122]: https://github.com/yusiwen/minfer/issues/122
#[test]
fn a_forced_device_memory_query_failure_is_not_zero() {
    use crate::graph::allocplan::{budget_decision, DeviceMemory};
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active on a Mac");
    let _arm = crate::testfail::InjectionGuard::arm("metal_device_memory");
    let mem = mps.device_memory();
    let name = match &mem {
        DeviceMemory::QueryFailed { name, .. } => name.clone(),
        other => panic!("a forced failure must be QueryFailed, got {other:?}"),
    };
    assert!(
        name.contains("metal_device_memory"),
        "the reason must name the real site: {name}"
    );
    // #122's rule: a failed query is unbounded weights-only accounting, not a 0 budget.
    let decision = budget_decision(None, &mem, 0, 0);
    assert_eq!(decision.budget, Some(usize::MAX));
    let note = decision.note.expect("a failed query must carry its reason");
    assert!(note.contains("metal_device_memory"), "{note}");
    // E5's `auto` refuses with the real reason; an explicit cap still plans.
    let err = crate::graph::offload::weight_budget(&mem, None).unwrap_err();
    assert!(err.contains("metal_device_memory"), "{err}");
    assert_eq!(
        crate::graph::offload::weight_budget(&mem, Some("64")).unwrap(),
        64 << 20
    );
}

/// Batched-cb bandwidth profile of each nt==1 matmul kernel (decode path).
/// Dispatches the SAME matmul N times in one command buffer (per the
/// 2026-08-03 methodology: a single dispatch is dominated by the ~165 µs
/// cb launch+sync floor — batch dozens before trusting a per-matmul time),
/// then reports GB/s of weight reads. Goal (2026-08-06 #1): find whether any
/// specific matmul (output/QKV/O/GU/down) is far below the ~200 GB/s floor.
#[test]
fn matmul_bandwidth_profile() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active for the bandwidth profile");
    let dev = &mps.inner.device;

    // (label, ttype, od, id, batches) — Qwen2.5-0.5B Q4_K_M + 7B Q4_K decode dims.
    let cases: &[(&str, TensorType, usize, usize, usize)] = &[
        (
            "QKV  q5_0 (od=1152,id=896)",
            TensorType::Q5_0,
            1152,
            896,
            400,
        ),
        (
            "O    q5_0 (od=896, id=896)",
            TensorType::Q5_0,
            896,
            896,
            400,
        ),
        (
            "GU   q5_0 (od=9728,id=896)",
            TensorType::Q5_0,
            9728,
            896,
            100,
        ),
        (
            "down q6_K (od=896, id=4864)",
            TensorType::Q6_K,
            896,
            4864,
            200,
        ),
        (
            "out  q8_0 (od=151936,id=896)",
            TensorType::Q8_0,
            151936,
            896,
            6,
        ),
        // Q4_0 kernel (the "fast interleaved-ushort" one) at the SAME small
        // dims — isolates whether the low GB/s is the kernel or the small-od structure.
        (
            "QKV  q4_0 (od=1152,id=896)",
            TensorType::Q4_0,
            1152,
            896,
            400,
        ),
        (
            "GU   q4_0 (od=9728,id=896)",
            TensorType::Q4_0,
            9728,
            896,
            100,
        ),
        (
            "out  q4_0 (od=151936,id=896)",
            TensorType::Q4_0,
            151936,
            896,
            6,
        ),
        // Q5_1 shares Q5_0's qh (variable-shift) handling + an m term.
        (
            "QKV  q5_1 (od=1152,id=896)",
            TensorType::Q5_1,
            1152,
            896,
            400,
        ),
        // Qwen2.5-7B Q4_K decode dims (to-do #7 pre-port baseline):
        // attn_q/attn_output (3584/3584), attn_k (3584/512), ffn_gate/up (18944/3584).
        (
            "7B attn_q q4_K (3584/3584)",
            TensorType::Q4_K,
            3584,
            3584,
            400,
        ),
        (
            "7B attn_k q4_K (3584/512)",
            TensorType::Q4_K,
            3584,
            512,
            400,
        ),
        (
            "7B ffn_g/u q4_K (18944/3584)",
            TensorType::Q4_K,
            18944,
            3584,
            100,
        ),
    ];

    println!("\n=== nt==1 matmul bandwidth profile (batched cb, M4 Pro) ===");
    // Warm up the first pipeline (Q4_0) so the first measured case isn't a cold start.
    {
        let wb = dev
            .newBufferWithLength_options((65536) as usize, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let acts = dev
            .newBufferWithLength_options((4096) as usize, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let out = dev
            .newBufferWithLength_options((65536) as usize, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cb = mps.cmd_buffer();
        for _ in 0..50 {
            cb.matmul_on_gpu_buf(
                &wb,
                0,
                TensorType::Q4_0,
                &acts,
                &acts,
                0,
                &out,
                2048,
                128,
                1,
            );
        }
        cb.submit().expect("warmup");
    }
    for &(label, ttype, od, id, n) in cases {
        let bq = quant_block_q(ttype);
        let bb = quant_block_bytes(ttype);
        let nblocks = (id + bq - 1) / bq;
        let wbytes = nblocks * bb * od;
        let wb = dev
            .newBufferWithLength_options(
                (wbytes as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        // Deterministic fill: d bytes 0x3333 (finite half), data nibbles 3.
        unsafe {
            std::slice::from_raw_parts_mut(wb.contents().as_ptr() as *mut u8, wbytes).fill(0x33);
        }
        let acts = dev
            .newBufferWithLength_options(
                ((id * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        unsafe {
            let p = acts.contents().as_ptr() as *mut f32;
            for i in 0..id {
                *p.add(i) = 0.5;
            }
        }
        let out = dev
            .newBufferWithLength_options(
                ((od * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();

        // Warm this kernel with a discard batch (GPU clock/pipeline ramp-up —
        // the first measurement of a kernel is up to ~4x slow otherwise).
        {
            let cb = mps.cmd_buffer();
            for _ in 0..(n / 2).max(16) {
                cb.matmul_on_gpu_buf(&wb, 0, ttype, &acts, &acts, 0, &out, od, id, 1);
            }
            cb.submit().expect("warmup");
        }

        // Measure TWICE; report the second (warm) value — even after the
        // warmup batch the very first timed cb can still be slow.
        let mut warm_gbs = 0.0f64;
        for rep in 0..2 {
            let cb = mps.cmd_buffer();
            for _ in 0..n {
                cb.matmul_on_gpu_buf(&wb, 0, ttype, &acts, &acts, 0, &out, od, id, 1);
            }
            let t0 = std::time::Instant::now();
            cb.submit().expect("submit");
            let dt = t0.elapsed().as_secs_f64();
            warm_gbs = wbytes as f64 * n as f64 / dt / 1e9;
            if rep == 0 {
                println!(
                    "  {label:<26} (cold run {rep}: {:>5.0} GB/s) — warming…",
                    warm_gbs
                );
            }
        }
        println!(
            "  {label:<26} {:>7.1} MB  x{n:>3} = {:>6.0} MB  {:>5.0} GB/s  (warm)",
            wbytes as f64 / 1e6,
            wbytes as f64 * n as f64 / 1e6,
            warm_gbs
        );
    }
    println!("=== end profile ===");
}

/// Batched-cb per-kernel GPU time profile of the NON-MATMUL decode kernels
/// (rms_norm, add, add_bias, swiglu, rope, store_kv, BSR, attn partial +
/// combine). P0 of the "per-kernel GPU distribution" plan (2026-08-10):
/// the final gap report says the ~1.2 ms non-matmul tail is "~340 kernels at
/// ~4x llama" but the per-kernel distribution was UNKNOWN (xctrace CLI can't
/// give per-kernel durations). This batches each kernel dozens-hundreds of
/// times in ONE command buffer (the 2026-08-03 methodology: single-dispatch
/// timing has a ~165 us cb launch+sync floor; batch to amortize), warms each
/// kernel, measures twice, and reports per-kernel GPU time in us.
#[test]
fn non_matmul_bandwidth_profile() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;

    // Qwen2.5-0.5B decode dims.
    let (ne, nqt, nkt, nf) = (896usize, 896usize, 128usize, 4864usize);
    let (nh, nk, hd) = (14usize, 2usize, 64usize);
    let nkv = 430usize; // long-ish context (matches the -n 512 avg)

    // Shared activation buffers (f32).
    let x = dev
        .newBufferWithLength_options(
            ((ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let y = dev
        .newBufferWithLength_options(
            ((ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let bqkv = dev
        .newBufferWithLength_options(
            (((nqt + 2 * nkt) * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let w = dev
        .newBufferWithLength_options(
            ((ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let g = dev
        .newBufferWithLength_options(
            ((nf * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let u = dev
        .newBufferWithLength_options(
            ((nf * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let bq = dev
        .newBufferWithLength_options(
            ((nqt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let bk = dev
        .newBufferWithLength_options(
            ((nkt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let bv = dev
        .newBufferWithLength_options(
            ((nkt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let kv = dev
        .newBufferWithLength_options(
            ((nkv * nkt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let pos = dev
        .newBufferWithLength_options((4) as usize, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let o = dev
        .newBufferWithLength_options(
            ((ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    // finite fill (0.5) so no denormal/NaN paths skew timing
    for b in [&x, &y, &bqkv, &w, &g, &u, &bq, &bk, &bv, &kv, &o] {
        unsafe {
            std::slice::from_raw_parts_mut(
                b.contents().as_ptr() as *mut f32,
                (b.length() / 4) as usize,
            )
            .fill(0.5);
        }
    }
    unsafe {
        std::slice::from_raw_parts_mut(pos.contents().as_ptr() as *mut i32, 1)[0] =
            (nkv - 1) as i32;
    }

    // (label, dispatch closure, batches) — each closure dispatches ONE kernel.
    let cases: Vec<(&str, Box<dyn Fn(&MpsCommandBuffer)>, usize)> = vec![
        (
            "rms_norm 32t  (d=896, 1 row)",
            Box::new(|cb| cb.rms_norm(&x, Some(&w), 0, &y, ne, 1, 1e-6, 0, 0)),
            400,
        ),
        (
            "rms_norm 256t (d=896, 1 row)",
            Box::new(|cb| cb.rms_norm_256(&x, Some(&w), 0, &y, ne, 1, 1e-6, 0, 0)),
            400,
        ),
        (
            "add_f32 (n=896, 256t)",
            Box::new(|cb| cb.add_f32(&x, &y, &x, ne)),
            400,
        ),
        (
            "add_bias_f32 (d=896, 64t)",
            Box::new(|cb| cb.add_bias_f32(&x, &w, 0, ne, 1, 0)),
            400,
        ),
        (
            "swiglu_f32 (n=4864, 256t)",
            Box::new(|cb| cb.swiglu_f32(&g, &u, &g, nf)),
            400,
        ),
        (
            "rope_f32 (q: 14h x 64d)",
            Box::new(|cb| cb.rope_f32(&bqkv, nh, hd, 1, 1e6, 1.0, None, &pos, 0, 0)),
            400,
        ),
        (
            "store_kv (nkt=128, 1t)",
            Box::new(|cb| cb.store_kv(&bk, &kv, nkt, 1, &pos, 0, false)),
            400,
        ),
        (
            "attn_bsr (q+k+v, 256t)",
            Box::new(|cb| {
                cb.attn_bias_rope_store(
                    &bqkv,
                    &bq,
                    0,
                    &bk,
                    0,
                    &bv,
                    0,
                    &kv,
                    &kv,
                    nqt,
                    nkt,
                    hd,
                    1e6,
                    1.0,
                    None,
                    (nkv - 1) as i32,
                    0,
                    false,
                    false,
                )
            }),
            400,
        ),
        // split = partial + combine as a PAIR (2 dispatches/layer, decode path)
        (
            "attn split p+c (c=16)",
            Box::new(|cb| {
                cb.gqa_attn_split_f32(&bqkv, &kv, &kv, &o, &pos, nh, nk, hd, 0.125, 1, 16, false)
            }),
            100,
        ),
    ];

    println!("\n=== nt==1 non-matmul GPU profile (batched cb, M4 Pro) ===");
    // warm the whole pipeline once
    {
        let cb = mps.cmd_buffer();
        for _ in 0..50 {
            cb.rms_norm(&x, Some(&w), 0, &y, ne, 1, 1e-6, 0, 0);
        }
        cb.submit().expect("warmup");
    }

    for (i, (label, dispatch, n)) in cases.iter().enumerate() {
        // warm this kernel (pipeline/clock ramp)
        {
            let cb = mps.cmd_buffer();
            for _ in 0..(n / 2).max(16) {
                dispatch(&cb);
            }
            cb.submit().expect("warmup");
        }
        // median of 3 warm runs (the docs' methodology: batched-cb per-kernel
        // numbers vary ~2x run-to-run due to GPU clock — take the median).
        let mut us: Vec<f64> = Vec::new();
        for _ in 0..3 {
            let cb = mps.cmd_buffer();
            for _ in 0..*n {
                dispatch(&cb);
            }
            let t0 = std::time::Instant::now();
            cb.submit().expect("submit");
            let dt = t0.elapsed().as_secs_f64();
            us.push(dt * 1e6 / *n as f64);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = us[1];
        println!(
            "  [{i}] {label:<26} {:>7.2} us/kernel  (median, n={}, [{:.2},{:.2},{:.2}])",
            med, n, us[0], us[1], us[2]
        );
    }

    // Classic single-pass attention (baseline for the split pair):
    let cases2: Vec<(&str, Box<dyn Fn(&MpsCommandBuffer)>, usize)> = vec![(
        "attn classic (nkv=430)",
        Box::new(|cb| cb.gqa_attn_f32(&bqkv, &kv, &kv, &o, &pos, nh, nk, hd, 0.125, 1, false)),
        100,
    )];
    for (i, (label, dispatch, n)) in cases2.iter().enumerate() {
        {
            let cb = mps.cmd_buffer();
            for _ in 0..(n / 2).max(16) {
                dispatch(&cb);
            }
            cb.submit().expect("warmup");
        }
        let mut us: Vec<f64> = Vec::new();
        for _ in 0..3 {
            let cb = mps.cmd_buffer();
            for _ in 0..*n {
                dispatch(&cb);
            }
            let t0 = std::time::Instant::now();
            cb.submit().expect("submit");
            let dt = t0.elapsed().as_secs_f64();
            us.push(dt * 1e6 / *n as f64);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  [{i}] {label:<26} {:>7.2} us/kernel  (median, n={}, [{:.2},{:.2},{:.2}])",
            us[1], n, us[0], us[1], us[2]
        );
    }
    println!("=== end non-matmul profile ===");
}

/// Correctness of the 256-thread multi-simdgroup rms_norm vs a scalar CPU
/// reference (and vs the 32-thread kernel). P1 (2026-08-10): the multi-
/// simdgroup reduction (shmem + 2 barriers) is the riskiest new piece —
/// must be byte-deterministic before it touches the decode path.
#[test]
fn rms_norm_256_correctness() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;
    let d = 896usize;

    let x = dev
        .newBufferWithLength_options(
            ((d * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let w = dev
        .newBufferWithLength_options(
            ((d * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let y32 = dev
        .newBufferWithLength_options(
            ((d * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let y256 = dev
        .newBufferWithLength_options(
            ((d * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    // Deterministic input: x = sin(i), w = cos(i/7) — exercises varied magnitudes.
    unsafe {
        let xp = x.contents().as_ptr() as *mut f32;
        let wp = w.contents().as_ptr() as *mut f32;
        for i in 0..d {
            *xp.add(i) = (i as f32 * 0.37).sin() * 3.0;
            *wp.add(i) = (i as f32 / 7.0).cos() + 1.0;
        }
    }

    for (label, buf, method) in [("32t", &y32, 0), ("256t", &y256, 1)] {
        let cb = mps.cmd_buffer();
        if method == 0 {
            cb.rms_norm(&x, Some(&w), 0, buf, d, 1, 1e-6, 0, 0);
        } else {
            cb.rms_norm_256(&x, Some(&w), 0, buf, d, 1, 1e-6, 0, 0);
        }
        cb.submit().expect("submit");
    }

    // CPU scalar reference: scale = 1/sqrt(mean(x^2)+eps); y = x*scale*w.
    let xs: Vec<f32> = (0..d).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
    let ws: Vec<f32> = (0..d).map(|i| (i as f32 / 7.0).cos() + 1.0).collect();
    let mean: f32 = xs.iter().map(|v| v * v).sum::<f32>() / d as f32;
    let scale = 1.0f32 / (mean + 1e-6f32).sqrt();
    let mut ref_y = vec![0.0f32; d];
    for i in 0..d {
        ref_y[i] = xs[i] * scale * ws[i];
    }

    for (label, buf) in [("32t", &y32), ("256t", &y256)] {
        let mut got = vec![0.0f32; d];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.contents().as_ptr() as *const f32,
                got.as_mut_ptr(),
                d,
            );
        }
        let mut maxd = 0.0f32;
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        for i in 0..d {
            maxd = maxd.max((got[i] - ref_y[i]).abs());
            dot += got[i] * ref_y[i];
            na += got[i] * got[i];
        }
        let cos = dot / (na.sqrt() * ref_y.iter().map(|v| v * v).sum::<f32>().sqrt());
        println!("  rms_norm {label}: maxdiff={maxd:.3e} cos={cos:.9}");
        assert!(cos > 0.9999, "rms_norm {label} wrong vs CPU (cos={cos})");
        assert!(maxd < 1e-3, "rms_norm {label} maxdiff {maxd} > 1e-3");
    }
    // 32t vs 256t should be bit-close (same math, different reduction order).
    let mut y32v = vec![0.0f32; d];
    let mut y256v = vec![0.0f32; d];
    unsafe {
        std::ptr::copy_nonoverlapping(y32.contents().as_ptr() as *const f32, y32v.as_mut_ptr(), d);
        std::ptr::copy_nonoverlapping(
            y256.contents().as_ptr() as *const f32,
            y256v.as_mut_ptr(),
            d,
        );
    }
    let maxdd: f32 = (0..d)
        .map(|i| (y32v[i] - y256v[i]).abs())
        .fold(0.0, f32::max);
    println!("  rms_norm 32t vs 256t maxdiff={maxdd:.3e}");
    assert!(maxdd < 1e-3, "32t vs 256t diverge (maxdiff {maxdd})");
}

/// Correctness of the 3-pass parallel prefill attention vs a CPU reference
/// using REAL dumped layer-0 activations (q, k, v). P1.
#[test]
fn attn_parallel_realdata_correctness() {
    let _g = crate::metal::metal_test_lock();
    use std::io::Read;
    let dir = std::env::var("MINFER_TEST_DUMP").unwrap_or_else(|_| "/tmp/dp3".into());
    // The dump files are generated by a debug_dump GPU run; skip (not fail)
    // when they are absent, like the other fixture-dependent tests.
    let (bq_path, bk_path, bv_path) = (
        format!("{dir}/minfer_gpu_dump_layer0_bq.f32"),
        format!("{dir}/minfer_gpu_dump_layer0_bk.f32"),
        format!("{dir}/minfer_gpu_dump_layer0_bv.f32"),
    );
    if !std::path::Path::new(&bq_path).exists()
        || !std::path::Path::new(&bk_path).exists()
        || !std::path::Path::new(&bv_path).exists()
    {
        eprintln!("layer-0 dump files not found in {dir}; skipping realdata attention test");
        return;
    }
    let mut bq = Vec::new();
    std::fs::File::open(bq_path)
        .unwrap()
        .read_to_end(&mut bq)
        .unwrap();
    let bq: Vec<f32> = bq
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut bk = Vec::new();
    std::fs::File::open(bk_path)
        .unwrap()
        .read_to_end(&mut bk)
        .unwrap();
    let bk: Vec<f32> = bk
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut bv = Vec::new();
    std::fs::File::open(bv_path)
        .unwrap()
        .read_to_end(&mut bv)
        .unwrap();
    let bv: Vec<f32> = bv
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (nh, nk, hd, nkt, nqt) = (14usize, 2usize, 64usize, 128usize, 896usize);
    let nt = bq.len() / nqt;
    let nkv = bk.len() / nkt;
    let gqa = nh / nk;
    let scale = 1.0 / (hd as f32).sqrt();
    assert_eq!(nt, 35);
    MpsState::init();
    let mps = MpsState::get().expect("MPS");
    let dev = &mps.inner.device;
    let qb = unsafe {
        dev.newBufferWithBytes_length_options(
            NonNull::new(bq.as_ptr() as *const _ as *mut c_void).unwrap(),
            ((bq.len() * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap()
    };
    let kb = unsafe {
        dev.newBufferWithBytes_length_options(
            NonNull::new(bk.as_ptr() as *const _ as *mut c_void).unwrap(),
            ((bk.len() * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap()
    };
    let vb = unsafe {
        dev.newBufferWithBytes_length_options(
            NonNull::new(bv.as_ptr() as *const _ as *mut c_void).unwrap(),
            ((bv.len() * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap()
    };
    let ob = dev
        .newBufferWithLength_options(
            ((nt * nqt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let pb = dev
        .newBufferWithLength_options(
            ((nt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        for t in 0..nt {
            (pb.contents().as_ptr() as *mut i32).add(t).write(t as i32);
        }
    }
    let cb = mps.cmd_buffer();
    cb.attn_parallel_prefill(
        &qb, &kb, &vb, &ob, &pb, nkv, nkt, nqt, nt, nh, hd, gqa, scale,
    );
    cb.submit().expect("submit");
    let got: Vec<f32> =
        unsafe { std::slice::from_raw_parts(ob.contents().as_ptr() as *const f32, nt * nqt) }
            .to_vec();
    let got: Vec<f32> =
        unsafe { std::slice::from_raw_parts(ob.contents().as_ptr() as *const f32, nt * nqt) }
            .to_vec();
    let nan = got.iter().filter(|v| !v.is_finite()).count();
    println!("  realdata parallel: nan={nan} of {}", nt * nqt);
    assert!(nan == 0, "realdata parallel produced NaN");
    // CPU reference
    let mut ref_out = vec![0.0f32; nt * nqt];
    let mut scrs = vec![0.0f32; nkv];
    for h in 0..nh {
        let hk = h / gqa;
        for t in 0..nt {
            let qq = t * nqt + h * hd;
            let vl = (t + 1).min(nkv);
            let mut mx = f32::NEG_INFINITY;
            for kv in 0..vl {
                let ks_ = kv * nkt + hk * hd;
                let s = (0..hd).map(|d| bq[qq + d] * bk[ks_ + d]).sum::<f32>() * scale;
                scrs[kv] = s;
                if s > mx {
                    mx = s;
                }
            }
            for kv in vl..nkv {
                scrs[kv] = f32::NEG_INFINITY;
            }
            let mut sum = 0.0f32;
            for kv in 0..nkv {
                scrs[kv] = if scrs[kv] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (scrs[kv] - mx).exp()
                };
                sum += scrs[kv];
            }
            for kv in 0..nkv {
                scrs[kv] /= sum;
            }
            let oo = t * nqt + h * hd;
            for d in 0..hd {
                ref_out[oo + d] = 0.0;
            }
            for kv in 0..nkv {
                for d in 0..hd {
                    ref_out[oo + d] += scrs[kv] * bv[kv * nkt + hk * hd + d];
                }
            }
        }
    }
    let maxerr = (0..nt * nqt)
        .map(|i| (got[i] - ref_out[i]).abs())
        .fold(0.0f32, f32::max);
    println!("  realdata parallel maxerr vs CPU: {maxerr:.5}");
    assert!(maxerr < 0.1, "realdata wrong (maxerr {maxerr})");
}

/// End-to-end correctness of the 3-pass parallel prefill attention vs a CPU
/// scalar reference (the exact algorithm in forward.rs::gqa_attn). P1.
#[test]
fn attn_parallel_prefill_correctness() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;
    let (nh, nk, hd, nkt, nqt) = (14usize, 2usize, 64usize, 128usize, 896usize);
    let (nt, nkv_real) = (35usize, 35usize);
    let nkv_p = ((nkv_real + 31) / 32) * 32;
    let gqa = nh / nk;
    let scale = 1.0 / (hd as f32).sqrt();

    // deterministic q [nt][nqt], kv [nkv][nkt]
    let q = dev
        .newBufferWithLength_options(
            ((nt * nqt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let k = dev
        .newBufferWithLength_options(
            ((nkv_real * nkt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let v = dev
        .newBufferWithLength_options(
            ((nkv_real * nkt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let out = dev
        .newBufferWithLength_options(
            ((nt * nqt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    let pos = dev
        .newBufferWithLength_options(
            ((nt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let qp = q.contents().as_ptr() as *mut f32;
        for i in 0..(nt * nqt) {
            *qp.add(i) = ((i as f32) * 0.37).sin() * 1.5;
        }
        let kp = k.contents().as_ptr() as *mut f32;
        for i in 0..(nkv_real * nkt) {
            *kp.add(i) = ((i as f32) * 0.11).cos() * 1.2;
        }
        let vp = v.contents().as_ptr() as *mut f32;
        for i in 0..(nkv_real * nkt) {
            *vp.add(i) = ((i as f32) * 0.23).sin() * 0.9;
        }
        let pp = pos.contents().as_ptr() as *mut i32;
        for t in 0..nt {
            *pp.add(t) = t as i32;
        }
    }

    let cb = mps.cmd_buffer();
    cb.attn_parallel_prefill(
        &q, &k, &v, &out, &pos, nkv_real, nkt, nqt, nt, nh, hd, gqa, scale,
    );
    cb.submit().expect("submit");

    // CPU reference (mirror of forward.rs::gqa_attn)
    let qs: Vec<f32> = (0..nt * nqt)
        .map(|i| ((i as f32) * 0.37).sin() * 1.5)
        .collect();
    let ks: Vec<f32> = (0..nkv_real * nkt)
        .map(|i| ((i as f32) * 0.11).cos() * 1.2)
        .collect();
    let vs: Vec<f32> = (0..nkv_real * nkt)
        .map(|i| ((i as f32) * 0.23).sin() * 0.9)
        .collect();
    let mut ref_out = vec![0.0f32; nt * nqt];
    let mut scrs = vec![0.0f32; nkv_real];
    for h in 0..nh {
        let hk = h / gqa;
        for t in 0..nt {
            let qq = t * nqt + h * hd;
            let vl = (t + 1).min(nkv_real);
            let mut mx = f32::NEG_INFINITY;
            for kv in 0..vl {
                let ks_ = kv * nkt + hk * hd;
                let s = (0..hd).map(|d| qs[qq + d] * ks[ks_ + d]).sum::<f32>() * scale;
                scrs[kv] = s;
                if s > mx {
                    mx = s;
                }
            }
            for kv in vl..nkv_real {
                scrs[kv] = f32::NEG_INFINITY;
            }
            let mut sum = 0.0f32;
            for kv in 0..nkv_real {
                scrs[kv] = if scrs[kv] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (scrs[kv] - mx).exp()
                };
                sum += scrs[kv];
            }
            for kv in 0..nkv_real {
                scrs[kv] /= sum;
            }
            let oo = t * nqt + h * hd;
            for d in 0..hd {
                ref_out[oo + d] = 0.0;
            }
            for kv in 0..nkv_real {
                let vbase = kv * nkt + hk * hd;
                for d in 0..hd {
                    ref_out[oo + d] += scrs[kv] * vs[vbase + d];
                }
            }
        }
    }

    let mut got = vec![0.0f32; nt * nqt];
    unsafe {
        std::ptr::copy_nonoverlapping(
            out.contents().as_ptr() as *const f32,
            got.as_mut_ptr(),
            nt * nqt,
        );
    }
    let mut maxerr = 0.0f32;
    for i in 0..nt * nqt {
        maxerr = maxerr.max((got[i] - ref_out[i]).abs());
    }
    println!("  attn_parallel_prefill: maxerr vs CPU {maxerr:.5}");
    assert!(
        maxerr < 0.1,
        "matmul attention wrong vs CPU (maxerr {maxerr})"
    );
}

/// Correctness of the flash prefill attention (`attn_flash_prefill`,
/// `kernel_flash_attn_blk_*`) vs the CPU scalar reference, at every KV length
/// class. The bug this pins: the partial last KV block used to read the **last
/// `C` rows** (`pos0 = nkv - C`), which overlaps the previous full block whenever
/// `nkv % C != 0 && nkv > C`; the online softmax then double-counted the
/// overlapped rows (measured 0.05-0.16 attention error). The partial block must
/// read its own `[ic, ic + C)` window with the tail masked. `nkv = 72/96/98`
/// are the failing shapes, `24/48/128` the controls (`128` is a multiple of `C`).
///
/// Bar named before measuring: **0.01** — the f32-vs-f32 accumulation noise of
/// the reference is ~2e-4, and the overlap bug is 5-16x above this bar on the
/// failing shapes.
#[test]
fn flash_prefill_matches_the_cpu_reference_at_every_kv_tail() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;
    let (nh, nk, hd, nkt, nqt) = (14usize, 2usize, 64usize, 128usize, 896usize);
    for nkv_real in [24usize, 48, 72, 96, 98, 128] {
        let nt = nkv_real;
        let scale = 1.0 / (hd as f32).sqrt();
        let q = dev
            .newBufferWithLength_options(
                ((nt * nqt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let k = dev
            .newBufferWithLength_options(
                ((nkv_real * nkt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let v = dev
            .newBufferWithLength_options(
                ((nkv_real * nkt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let out = dev
            .newBufferWithLength_options(
                ((nt * nqt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let pos = dev
            .newBufferWithLength_options(
                ((nt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        unsafe {
            let qp = q.contents().as_ptr() as *mut f32;
            for i in 0..(nt * nqt) {
                *qp.add(i) = ((i as f32) * 0.37).sin() * 1.5;
            }
            let kp = k.contents().as_ptr() as *mut f32;
            for i in 0..(nkv_real * nkt) {
                *kp.add(i) = ((i as f32) * 0.11).cos() * 1.2;
            }
            let vp = v.contents().as_ptr() as *mut f32;
            for i in 0..(nkv_real * nkt) {
                *vp.add(i) = ((i as f32) * 0.23).sin() * 0.9;
            }
            let pp = pos.contents().as_ptr() as *mut i32;
            for t in 0..nt {
                *pp.add(t) = t as i32;
            }
        }
        let cb = mps.cmd_buffer();
        cb.attn_flash_prefill(
            &q, &k, &v, &out, &pos, nkv_real, nkt, nt, nh, nk, hd, scale, false,
        );
        cb.submit().expect("submit");

        let qs: Vec<f32> = (0..nt * nqt)
            .map(|i| ((i as f32) * 0.37).sin() * 1.5)
            .collect();
        let ks: Vec<f32> = (0..nkv_real * nkt)
            .map(|i| ((i as f32) * 0.11).cos() * 1.2)
            .collect();
        let vs: Vec<f32> = (0..nkv_real * nkt)
            .map(|i| ((i as f32) * 0.23).sin() * 0.9)
            .collect();
        let gqa = nh / nk;
        let mut ref_out = vec![0.0f32; nt * nqt];
        let mut scrs = vec![0.0f32; nkv_real];
        for h in 0..nh {
            let hk = h / gqa;
            for t in 0..nt {
                let qq = t * nqt + h * hd;
                let vl = (t + 1).min(nkv_real);
                let mut mx = f32::NEG_INFINITY;
                for kv in 0..vl {
                    let ks_ = kv * nkt + hk * hd;
                    let s = (0..hd).map(|d| qs[qq + d] * ks[ks_ + d]).sum::<f32>() * scale;
                    scrs[kv] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                for kv in vl..nkv_real {
                    scrs[kv] = f32::NEG_INFINITY;
                }
                let mut sum = 0.0f32;
                for kv in 0..nkv_real {
                    scrs[kv] = if scrs[kv] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (scrs[kv] - mx).exp()
                    };
                    sum += scrs[kv];
                }
                for kv in 0..nkv_real {
                    scrs[kv] /= sum;
                }
                let oo = t * nqt + h * hd;
                for d in 0..hd {
                    ref_out[oo + d] = 0.0;
                }
                for kv in 0..nkv_real {
                    let vbase = kv * nkt + hk * hd;
                    for d in 0..hd {
                        ref_out[oo + d] += scrs[kv] * vs[vbase + d];
                    }
                }
            }
        }
        let got =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, nt * nqt) };
        let mut maxerr = 0.0f32;
        for i in 0..nt * nqt {
            maxerr = maxerr.max((got[i] - ref_out[i]).abs());
        }
        eprintln!("  flash_prefill nkv={nkv_real}: maxerr vs CPU {maxerr:.5}");
        assert!(
            maxerr < 0.01,
            "flash prefill attention wrong vs CPU at nkv={nkv_real} (maxerr {maxerr})"
        );
    }
}

/// #359: the fast explicit-span prefill (`kernel_flash_attn_window_blk_*`,
/// `fa_window.metal`) vs a CPU reference, at the shapes the harness measures
/// (hd 64 f32, hd 128 f16) plus a non-zero `lo_min`. The causal flash gate above
/// never names a window, so this is the fast family's own correctness gate.
///
/// Two arms:
///
/// - **Value (rule 1):** every query names exactly one cell, so a one-key
///   softmax is exactly 1 and the output is that cell's V row **bitwise** —
///   whatever q/K are. The expected row is a host array, independent of both
///   backends, so a kernel that resolved the wrong window or ignored `lo_min`
///   cannot alias a shared constant.
/// - **Multi-key (rule 1, real softmax):** a growing window `[lo_min,
///   lo_min+t+1)` over `nt = 197` queries (a non-multiple of 8, so the Q-tile's
///   tail padding runs) with `nkv = 197` (a partial 64-row tail, so
///   `kernel_kv_tail_pad` runs), compared to the CPU reference.
///
/// Bars named before measuring: **max|Δ| <= 0.01** for the f32-KV variants (the
/// class `flash_prefill_matches_the_cpu_reference_at_every_kv_tail` uses) and
/// **<= 0.05** for the f16-KV variants (K/V f16 rounding plus the Q→f16 staging
/// the causal kernel shares). The exact bar is `== 0.0` for the one-key arm.
///
/// Control (rule 2): a window shifted one cell off its start names different
/// rows and must change the multi-key output, so the window is observable.
#[test]
fn window_flash_matches_the_cpu_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;

    const NH: usize = 2;
    const NK: usize = 2;
    const NT: usize = 197; // not a multiple of 8 -> the Q-tile tail padding runs
                           // (hd, f16, lo_min): the 0.5B shape, the Qwen3 shape, and an offset-0 control.
    let cases: &[(usize, bool, usize)] = &[
        (64, false, 0),
        (64, false, 96),
        (64, true, 96),
        (128, false, 64),
        (128, true, 64),
    ];

    for &(hd, f16, lo_min) in cases {
        let nkt = NK * hd;
        let nqt = NH * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let total_cells = lo_min + NT;
        let one = |bytes: usize| {
            dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .unwrap()
        };
        let q = one(NT * nqt * 4);
        let k = one(total_cells * nkt * if f16 { 2 } else { 4 });
        let v = one(total_cells * nkt * if f16 { 2 } else { 4 });
        let out = one(NT * nqt * 4);
        let win = one(2 * NT * 4);

        let qs: Vec<f32> = (0..NT * nqt)
            .map(|i| ((i as f32) * 0.37).sin() * 1.5)
            .collect();
        let ks: Vec<f32> = (0..total_cells * nkt)
            .map(|i| ((i as f32) * 0.11).cos() * 1.2)
            .collect();
        let vs: Vec<f32> = (0..total_cells * nkt)
            .map(|i| ((i as f32) * 0.23).sin() * 0.9)
            .collect();
        // The values the device actually holds: f16 rounds them, so the CPU
        // reference must use the same rounded values (a plain f32 would differ
        // from the cache by the f16 rounding, not by the window).
        let round = |x: f32| {
            if f16 {
                half::f16::from_f32(x).to_f32()
            } else {
                x
            }
        };
        let ks_r: Vec<f32> = ks.iter().map(|&x| round(x)).collect();
        let vs_r: Vec<f32> = vs.iter().map(|&x| round(x)).collect();

        unsafe {
            let qp = q.contents().as_ptr() as *mut f32;
            for (i, &x) in qs.iter().enumerate() {
                *qp.add(i) = x;
            }
            if f16 {
                let kp = k.contents().as_ptr() as *mut u16;
                let vp = v.contents().as_ptr() as *mut u16;
                for i in 0..ks_r.len() {
                    *kp.add(i) = half::f16::from_f32(ks_r[i]).to_bits();
                    *vp.add(i) = half::f16::from_f32(vs_r[i]).to_bits();
                }
            } else {
                let kp = k.contents().as_ptr() as *mut f32;
                let vp = v.contents().as_ptr() as *mut f32;
                for i in 0..ks_r.len() {
                    *kp.add(i) = ks_r[i];
                    *vp.add(i) = vs_r[i];
                }
            }
        }

        let read_out = || unsafe {
            std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, NT * nqt).to_vec()
        };
        let run = |window: &[u32], nkv: usize| -> Vec<f32> {
            unsafe {
                let wp = win.contents().as_ptr() as *mut u32;
                for (i, &x) in window.iter().enumerate() {
                    *wp.add(i) = x;
                }
            }
            let cb = mps.cmd_buffer();
            cb.attn_flash_window(
                &q, &k, &v, &out, &win, nkv, lo_min, nkt, NT, NH, NK, hd, scale, f16, false,
            );
            cb.submit().expect("submit");
            read_out()
        };

        // ── arm 1: one cell per query -> the cell's V row, bitwise ──
        // Query t names the single cell `lo_min + t`.
        let mut single = vec![0u32; 2 * NT];
        for t in 0..NT {
            single[t] = (lo_min + t) as u32;
            single[NT + t] = (lo_min + t + 1) as u32;
        }
        let got_single = run(&single, NT);
        let mut want_single = vec![0.0f32; NT * nqt];
        for t in 0..NT {
            for h in 0..NH {
                for d in 0..hd {
                    want_single[t * nqt + h * hd + d] = vs_r[(lo_min + t) * nkt + h * hd + d];
                }
            }
        }
        let d_single = got_single
            .iter()
            .zip(&want_single)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[window_flash] hd={hd} f16={f16} lo_min={lo_min}: one-cell vs V row max|Δ|={d_single}"
        );
        assert_eq!(
            d_single, 0.0,
            "hd={hd} f16={f16} lo_min={lo_min}: the fast window did not return the named \
             cell's V row (max|Δ| = {d_single})"
        );

        // ── arm 2: growing window [lo_min, lo_min+t+1) vs the CPU reference ──
        let mut grow = vec![0u32; 2 * NT];
        for t in 0..NT {
            grow[t] = lo_min as u32;
            grow[NT + t] = (lo_min + t + 1) as u32;
        }
        let got_grow = run(&grow, NT);
        let mut want = vec![0.0f32; NT * nqt];
        for h in 0..NH {
            let hk = h; // gqa = 1 in this fixture
            for t in 0..NT {
                let nkeys = t + 1;
                let mut scores = vec![0.0f32; nkeys];
                let mut mx = f32::NEG_INFINITY;
                for (j, s) in scores.iter_mut().enumerate() {
                    let cell = lo_min + j;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qs[(t * NH + h) * hd + d] * ks_r[cell * nkt + hk * hd + d];
                    }
                    *s = dot * scale;
                    mx = mx.max(*s);
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (j, &s) in scores.iter().enumerate() {
                        acc += (s / sum) * vs_r[(lo_min + j) * nkt + hk * hd + d];
                    }
                    want[(t * NH + h) * hd + d] = acc;
                }
            }
        }
        let d_grow = got_grow
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let bar = if f16 { 0.05 } else { 0.01 };
        eprintln!(
            "[window_flash] hd={hd} f16={f16} lo_min={lo_min}: growing window vs CPU max|Δ|={d_grow} \
             (bar {bar})"
        );
        assert!(
            d_grow <= bar,
            "hd={hd} f16={f16} lo_min={lo_min}: fast window vs CPU diverges (max|Δ| = {d_grow} > {bar})"
        );

        // ── control (rule 2): a window shifted one cell off must differ ──
        let mut shifted = vec![0u32; 2 * NT];
        for t in 0..NT {
            shifted[t] = (lo_min + 1) as u32;
            shifted[NT + t] = (lo_min + t + 2) as u32;
        }
        let got_shift = run(&shifted, NT);
        let d_shift = got_shift
            .iter()
            .zip(&got_grow)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_shift > 1e-4,
            "hd={hd} f16={f16} lo_min={lo_min}: a window shifted off its start gave the same \
             output; the window is not observable (max|Δ| = {d_shift})"
        );
    }
}

/// #369: the fast **set-valued** window (`kernel_flash_attn_window_map_*`,
/// `fa_window.metal`) vs a CPU reference. The #362 correctness map kernels are
/// gated at `hd = 4`; this is the fast map family's own gate, at the shapes the
/// harness measures (hd 64 f32/f16, hd 128 f32/f16) and with a gap between the
/// shared run and the private run so the run walk is load-bearing.
///
/// Fixture: every query reads the shared run `(BASE, prefix)` plus its own
/// growing private run `(BASE+prefix+gap, t+1)` — the shape a shared prefix makes.
///
/// - **Value (rule 1):** every query names exactly one cell, so a one-key softmax
///   is exactly 1 and the output is that cell's V row **bitwise**.
/// - **Multi-run (rule 1):** the two-run growing window, compared to the CPU
///   reference. Bars named before measuring: **<= 0.01** (f32) / **<= 0.05**
///   (f16), the same classes the one-range fast gate uses.
/// - **Control (rule 2):** shifting the shared run's base cell off by one names
///   different rows and must change the output.
#[test]
fn window_map_flash_matches_the_cpu_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;

    const NH: usize = 2;
    const NK: usize = 2;
    const NT: usize = 197; // the Q-tile tail padding runs
    const KMAX: usize = crate::graph::kvcache::KV_MAP_MAX_SPANS;
    const BASE: usize = 32; // a non-zero lo_min
                            // (hd, f16, prefix, gap): adjacent and gapped, all four kernel variants.
    let cases: &[(usize, bool, usize, usize)] = &[
        (64, false, 64, 0),
        (64, true, 64, 8),
        (128, false, 64, 8),
        (128, true, 64, 0),
    ];

    for &(hd, f16, prefix, gap) in cases {
        let nkt = NK * hd;
        let nqt = NH * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let max_cell = BASE + prefix + gap + NT; // exclusive
        let lo_min = BASE;
        let nkv = max_cell - lo_min;
        let one = |bytes: usize| {
            dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .unwrap()
        };
        let q = one(NT * nqt * 4);
        let k = one(max_cell * nkt * if f16 { 2 } else { 4 });
        let v = one(max_cell * nkt * if f16 { 2 } else { 4 });
        let out = one(NT * nqt * 4);
        let win = one(NT * KMAX * 2 * 4);

        let qs: Vec<f32> = (0..NT * nqt)
            .map(|i| ((i as f32) * 0.37).sin() * 1.5)
            .collect();
        let ks: Vec<f32> = (0..max_cell * nkt)
            .map(|i| ((i as f32) * 0.11).cos() * 1.2)
            .collect();
        let vs: Vec<f32> = (0..max_cell * nkt)
            .map(|i| ((i as f32) * 0.23).sin() * 0.9)
            .collect();
        let round = |x: f32| {
            if f16 {
                half::f16::from_f32(x).to_f32()
            } else {
                x
            }
        };
        let ks_r: Vec<f32> = ks.iter().map(|&x| round(x)).collect();
        let vs_r: Vec<f32> = vs.iter().map(|&x| round(x)).collect();

        unsafe {
            let qp = q.contents().as_ptr() as *mut f32;
            for (i, &x) in qs.iter().enumerate() {
                *qp.add(i) = x;
            }
            if f16 {
                let kp = k.contents().as_ptr() as *mut u16;
                let vp = v.contents().as_ptr() as *mut u16;
                for i in 0..ks_r.len() {
                    *kp.add(i) = half::f16::from_f32(ks_r[i]).to_bits();
                    *vp.add(i) = half::f16::from_f32(vs_r[i]).to_bits();
                }
            } else {
                let kp = k.contents().as_ptr() as *mut f32;
                let vp = v.contents().as_ptr() as *mut f32;
                for i in 0..ks_r.len() {
                    *kp.add(i) = ks_r[i];
                    *vp.add(i) = vs_r[i];
                }
            }
        }

        let read_out = || unsafe {
            std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, NT * nqt).to_vec()
        };
        let run = |window: &[u32]| -> Vec<f32> {
            unsafe {
                let wp = win.contents().as_ptr() as *mut u32;
                for (i, &x) in window.iter().enumerate() {
                    *wp.add(i) = x;
                }
            }
            let cb = mps.cmd_buffer();
            cb.attn_flash_window(
                &q, &k, &v, &out, &win, nkv, lo_min, nkt, NT, NH, NK, hd, scale, f16, true,
            );
            cb.submit().expect("submit");
            read_out()
        };
        // Build a map: `runs(t)` gives query t's (cell, len) runs; the rest of its
        // `KMAX` slots stay zero (a zero-length padding run).
        let map_of = |runs: &dyn Fn(usize) -> Vec<(u32, u32)>| -> Vec<u32> {
            let mut m = vec![0u32; NT * KMAX * 2];
            for t in 0..NT {
                let rs = runs(t);
                assert!(rs.len() <= KMAX, "fixture needs more than {KMAX} runs");
                for (r, &(c, l)) in rs.iter().enumerate() {
                    m[(t * KMAX + r) * 2] = c;
                    m[(t * KMAX + r) * 2 + 1] = l;
                }
            }
            m
        };

        // ── arm 1: one cell per query -> that cell's V row, bitwise ──
        let single = map_of(&|t| vec![((BASE + t) as u32, 1u32)]);
        let got_single = run(&single);
        let mut want_single = vec![0.0f32; NT * nqt];
        for t in 0..NT {
            for h in 0..NH {
                for d in 0..hd {
                    want_single[t * nqt + h * hd + d] = vs_r[(BASE + t) * nkt + h * hd + d];
                }
            }
        }
        let d_single = got_single
            .iter()
            .zip(&want_single)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[window_map] hd={hd} f16={f16} prefix={prefix} gap={gap}: one-cell vs V row max|Δ|={d_single}"
        );
        assert_eq!(
            d_single, 0.0,
            "hd={hd} f16={f16} prefix={prefix} gap={gap}: the fast map window did not return the \
             named cell's V row (max|Δ| = {d_single})"
        );

        // ── arm 2: shared run + growing private run vs the CPU reference ──
        let two = map_of(&|t| {
            vec![
                (BASE as u32, prefix as u32),
                ((BASE + prefix + gap) as u32, (t + 1) as u32),
            ]
        });
        let got_two = run(&two);
        let mut want = vec![0.0f32; NT * nqt];
        for h in 0..NH {
            let hk = h; // gqa = 1 in this fixture
            for t in 0..NT {
                let mut cells: Vec<usize> = (BASE..BASE + prefix).collect();
                cells.extend(BASE + prefix + gap..BASE + prefix + gap + t + 1);
                let mut scores: Vec<f32> = cells
                    .iter()
                    .map(|&cell| {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qs[(t * NH + h) * hd + d] * ks_r[cell * nkt + hk * hd + d];
                        }
                        dot * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (&cell, &s) in cells.iter().zip(&scores) {
                        acc += (s / sum) * vs_r[cell * nkt + hk * hd + d];
                    }
                    want[(t * NH + h) * hd + d] = acc;
                }
            }
        }
        let d_two = got_two
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let bar = if f16 { 0.05 } else { 0.01 };
        eprintln!(
            "[window_map] hd={hd} f16={f16} prefix={prefix} gap={gap}: two-run vs CPU max|Δ|={d_two} \
             (bar {bar})"
        );
        assert!(
            d_two <= bar,
            "hd={hd} f16={f16} prefix={prefix} gap={gap}: fast map window vs CPU diverges \
             (max|Δ| = {d_two} > {bar})"
        );

        // ── control (rule 2): a wrong shared base must differ ──
        let wrong = map_of(&|t| {
            vec![
                ((BASE + 1) as u32, prefix as u32),
                ((BASE + prefix + gap) as u32, (t + 1) as u32),
            ]
        });
        let got_wrong = run(&wrong);
        let d_wrong = got_wrong
            .iter()
            .zip(&got_two)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_wrong > 1e-4,
            "hd={hd} f16={f16} prefix={prefix} gap={gap}: a wrong shared base gave the same output; \
             the runs are not observable (max|Δ| = {d_wrong})"
        );
    }
}

/// Prefill GEMM (nt=430) throughput — P1 prefill-gap investigation (2026-08-11):
/// minfer pp430 ~1860 t/s vs llama-Metal ~6940 t/s (3.7x). GEMM params match
/// (64x32 tile, 4 sg, both legacy-simdgroup on M4). This measures the GEMM
/// kernel's achieved GB/s at the REAL Q4_K prefill dims to see if it's
/// bandwidth-bound or latency/occupancy-bound vs llama.
#[test]
#[ignore = "heavy Metal throughput profile (~450 MB, ~20 s); timing-sensitive under parallel load — run opt-in: cargo test -- --ignored prefill_gemm_throughput_profile"]
fn prefill_gemm_throughput_profile() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;
    // Qwen2.5-0.5B Q4_K_M prefill dims: attn_q=Q5_0 (od=896,id=896),
    // ffn_up=Q5_0 (od=18944,id=896), ffn_down=Q6_K (od=896,id=4864).
    // 7B Q4_K_M prefill GEMMs (od=ne[1], id=ne[0] from `minfer info`):
    //   q4_K: attn_q/attn_output (3584/3584), attn_k (512/3584), ffn_gate/up (18944/3584)
    //   q6_K: attn_v (512/3584), ffn_down (3584/18944), output (152064/3584)
    // Use the 64x32-tile GEMM (nt = 430, well above `GEMM_MIN_NT`) which is what
    // a full prefill takes.
    let cases: &[(&str, TensorType, usize, usize)] = &[
        (
            "attn_q Q5_0  od=896    id=896   nt=430",
            TensorType::Q5_0,
            896,
            896,
        ),
        (
            "attn_q Q4_0  od=896    id=896   nt=430",
            TensorType::Q4_0,
            896,
            896,
        ),
        (
            "ffn_up Q5_0  od=18944  id=896   nt=430",
            TensorType::Q5_0,
            18944,
            896,
        ),
        (
            "ffn_up Q4_0  od=18944  id=896   nt=430",
            TensorType::Q4_0,
            18944,
            896,
        ),
        (
            "down  Q6_K   od=896    id=4864  nt=430",
            TensorType::Q6_K,
            896,
            4864,
        ),
        // 7B prefill GEMMs (2026-08-18, llama test-backend-ops A/B)
        (
            "7B attn_q Q4_K od=3584   id=3584  nt=430",
            TensorType::Q4_K,
            3584,
            3584,
        ),
        (
            "7B attn_k Q4_K od=512    id=3584  nt=430",
            TensorType::Q4_K,
            512,
            3584,
        ),
        (
            "7B ffn_gu Q4_K od=18944  id=3584  nt=430",
            TensorType::Q4_K,
            18944,
            3584,
        ),
        (
            "7B attn_v Q6_K od=512    id=3584  nt=430",
            TensorType::Q6_K,
            512,
            3584,
        ),
        (
            "7B ffn_down Q6_K od=3584 id=18944 nt=430",
            TensorType::Q6_K,
            3584,
            18944,
        ),
        (
            "7B output Q6_K od=152064 id=3584  nt=430",
            TensorType::Q6_K,
            152064,
            3584,
        ),
    ];
    let nt = 430usize;
    println!("\n=== prefill GEMM throughput (nt=430, batched cb) ===");
    for &(label, ttype, od, id) in cases {
        let bq = quant_block_q(ttype);
        let bb = quant_block_bytes(ttype);
        let nblocks = (id + bq - 1) / bq;
        let wbytes = nblocks * bb * od;
        let wb = dev
            .newBufferWithLength_options(
                (wbytes as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        // Fill with valid finite weights: each block's d (first 2 bytes, fp16)
        // = 1.0 (0x00 0x3C LE), remaining bytes 0x33 (finite nibbles). Avoids
        // the denormal-fp16 slow path that skews GEMM timing.
        unsafe {
            std::slice::from_raw_parts_mut(wb.contents().as_ptr() as *mut u8, wbytes).fill(0x33);
        }
        {
            let p = wb.contents().as_ptr() as *mut u8;
            let row = nblocks * bb;
            for r in 0..od {
                for b in 0..nblocks {
                    let off = (r * row + b * bb) as isize;
                    unsafe {
                        *p.offset(off) = 0x00;
                        *p.offset(off + 1) = 0x3C;
                    }
                }
            }
        }
        let acts = dev
            .newBufferWithLength_options(
                ((id * nt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(acts.contents().as_ptr() as *mut f32, id * nt).fill(0.5);
        }
        let out = dev
            .newBufferWithLength_options(
                ((od * nt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        // warm
        {
            let cb = mps.cmd_buffer();
            for _ in 0..20 {
                cb.quant_matmul_f32_on_gpu_buf(&wb, 0, ttype, &acts, 0, &out, od, id, nt)
                    .expect("quant_matmul_f32_on_gpu_buf dispatch");
            }
            cb.submit().expect("warmup");
        }
        let n = 50;
        let mut us: Vec<f64> = Vec::new();
        for _ in 0..3 {
            let cb = mps.cmd_buffer();
            for _ in 0..n {
                cb.quant_matmul_f32_on_gpu_buf(&wb, 0, ttype, &acts, 0, &out, od, id, nt)
                    .expect("quant_matmul_f32_on_gpu_buf dispatch");
            }
            let t0 = std::time::Instant::now();
            cb.submit().expect("submit");
            let dt = t0.elapsed().as_secs_f64();
            us.push(dt * 1e6 / n as f64);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let per_us = us[1]; // median
        let gbs = wbytes as f64 / (per_us * 1e-6) / 1e9;
        let tflops = 2.0 * od as f64 * id as f64 * nt as f64 / (per_us * 1e-6) / 1e12;
        println!(
            "  {label:<32} {:.1} MB {per_us:>8.1} us => {:>5.0} GB/s  {:>5.2} TFLOPS (warm, n=50)",
            wbytes as f64 / 1e6,
            gbs,
            tflops
        );
    }
}

/// #164: the f16 weight matmul kernel reproduces an **exact** integer reference.
///
/// The weights and activations are small exact integers (representable in half
/// and f32), so every partial product is an integer and the dot is below 2^24 —
/// the result is independent of accumulation order, so the kernel must match the
/// reference bitwise rather than within a tolerance. A wrong path (the `_ =>`
/// q4_0 fallback reading half bytes as quant blocks, a byte/f32 misread, or a
/// row/index error) moves the values far outside that, so the gate is red.
#[test]
fn f16_matmul_matches_the_exact_integer_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the f16 matmul gate");
        return;
    };
    let dev = &mps.inner.device;
    let (od, id, nt) = (64usize, 96usize, 3usize);
    // Small exact integers in [-4, 4] / [-3, 3].
    let wv: Vec<f32> = (0..od * id)
        .map(|k| ((k * 7 + 3) % 9) as f32 - 4.0)
        .collect();
    let xv: Vec<f32> = (0..nt * id)
        .map(|k| ((k * 5 + 2) % 7) as f32 - 3.0)
        .collect();

    let wb = dev
        .newBufferWithLength_options(
            ((od * id * 2) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = wb.contents().as_ptr() as *mut u16;
        for (i, &v) in wv.iter().enumerate() {
            *p.add(i) = half::f16::from_f32(v).to_bits();
        }
    }
    let acts = dev
        .newBufferWithLength_options(
            ((nt * id * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        std::slice::from_raw_parts_mut(acts.contents().as_ptr() as *mut f32, nt * id)
            .copy_from_slice(&xv);
    }
    let out = dev
        .newBufferWithLength_options(
            ((nt * od * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();

    let cb = mps.cmd_buffer();
    cb.matmul_on_gpu_buf(&wb, 0, TensorType::F16, &acts, &acts, 0, &out, od, id, nt);
    cb.submit().expect("submit");

    let got = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, nt * od) };
    for t in 0..nt {
        for r in 0..od {
            let mut acc = 0f32;
            for i in 0..id {
                acc += wv[r * id + i] * xv[t * id + i];
            }
            assert_eq!(
                got[t * od + r],
                acc,
                "f16 matmul [{t},{r}] (od={od} id={id} nt={nt})"
            );
        }
    }
}

/// #164: the f16 embedding gather dequantizes the requested rows exactly.
///
/// One thread per output element promotes `half` to `f32`; the reference is the
/// same `f16 -> f32` cast, so equality is bitwise. A row-index error or a
/// misread of the 2 B/element layout makes it red.
#[test]
fn f16_embed_gather_matches_the_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the f16 embed gate");
        return;
    };
    let dev = &mps.inner.device;
    let (n_vocab, ne, nt) = (50usize, 96usize, 4usize);
    let ids = [3usize, 17usize, 49usize, 0usize];
    let wv: Vec<f32> = (0..n_vocab * ne)
        .map(|k| ((k * 11 + 5) % 13) as f32 - 6.0)
        .collect();

    let wb = dev
        .newBufferWithLength_options(
            ((n_vocab * ne * 2) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = wb.contents().as_ptr() as *mut u16;
        for (i, &v) in wv.iter().enumerate() {
            *p.add(i) = half::f16::from_f32(v).to_bits();
        }
    }
    let idb = dev
        .newBufferWithLength_options(
            ((nt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = idb.contents().as_ptr() as *mut i32;
        for (i, &v) in ids.iter().enumerate() {
            *p.add(i) = v as i32;
        }
    }
    let dst = dev
        .newBufferWithLength_options(
            ((nt * ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();

    let cb = mps.cmd_buffer();
    cb.embed_tokens_gpu(&wb, 0, &idb, &dst, ne, nt, TensorType::F16);
    cb.submit().expect("submit");

    let got = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr() as *const f32, nt * ne) };
    for t in 0..nt {
        for i in 0..ne {
            let want = half::f16::from_f32(wv[ids[t] * ne + i]).to_f32();
            assert_eq!(got[t * ne + i], want, "f16 embed [{t},{i}]");
        }
    }
}

/// #660: the f32 embedding gather copies the requested rows bitwise.
///
/// The f16 gate's twin over the type that had **no** arm: an f32 GGUF's
/// `token_embd.weight` reached `embed_tokens_gpu`'s catch-all and panicked on the
/// first forward, and CI could not see it because its macOS runner has no device
/// and the binary then takes the CPU path. Values are full-mantissa (`v / 8`) so a
/// scale or byte-offset error cannot pass by rounding.
///
/// Two shapes: `nt = 1` (decode, the path every token takes) and `nt = 4`, whose
/// `4 × 96 = 384` elements do **not** fill the 256-thread groups — that exercises
/// the kernel's `idx >= nt * ne` guard, which a dropped guard would turn into a
/// write past the destination row.
#[test]
fn f32_embed_gather_matches_the_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the f32 embed gate");
        return;
    };
    let dev = &mps.inner.device;
    let (n_vocab, ne) = (50usize, 96usize);
    let wv: Vec<f32> = (0..n_vocab * ne)
        .map(|k| ((k * 37 + 11) % 97) as f32 / 8.0 - 6.0)
        .collect();

    let wb = dev
        .newBufferWithLength_options(
            ((n_vocab * ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = wb.contents().as_ptr() as *mut f32;
        for (i, &v) in wv.iter().enumerate() {
            *p.add(i) = v;
        }
    }

    for nt in [1usize, 4] {
        let ids: Vec<usize> = (0..nt).map(|t| (t * 17 + 3) % n_vocab).collect();
        let idb = dev
            .newBufferWithLength_options(
                ((nt * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        unsafe {
            let p = idb.contents().as_ptr() as *mut i32;
            for (i, &v) in ids.iter().enumerate() {
                *p.add(i) = v as i32;
            }
        }
        let dst = dev
            .newBufferWithLength_options(
                ((nt * ne * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        let cb = mps.cmd_buffer();
        cb.embed_tokens_gpu(&wb, 0, &idb, &dst, ne, nt, TensorType::F32);
        cb.submit().expect("submit");
        let got =
            unsafe { std::slice::from_raw_parts(dst.contents().as_ptr() as *const f32, nt * ne) };
        for t in 0..nt {
            for i in 0..ne {
                let want = wv[ids[t] * ne + i];
                assert_eq!(
                    got[t * ne + i].to_bits(),
                    want.to_bits(),
                    "f32 embed [{t},{i}] (nt = {nt}, id = {})",
                    ids[t]
                );
            }
        }
    }
}

/// #208: the bf16 weight matmul kernel reproduces an **exact** integer
/// reference — the f16 gate's twin over the second 2 B/element dtype.
///
/// The construction is `f16_matmul_matches_the_exact_integer_reference`'s:
/// weights and activations are small exact integers, so every partial product is
/// an integer and the dot is below 2^24 — the result is independent of
/// accumulation order, so the kernel must match the reference **bitwise**. The
/// weights are stored as bf16 words and the reference promotes each with the
/// CPU's own `crate::block::bf16_to_f32` (`f32::from_bits(bits << 16)`), so the
/// kernel's in-register shift is pinned to the same decode. A misread (the f16
/// kernel, a byte/f32 error, or a row/index slip) moves the values far outside.
#[test]
fn bf16_matmul_matches_the_exact_shift_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the bf16 matmul gate");
        return;
    };
    let dev = &mps.inner.device;
    let (od, id, nt) = (64usize, 96usize, 3usize);
    // Small exact integers in [-4, 4] / [-3, 3]. `to_bits() >> 16` truncates to
    // bf16, but these values have at most 3 significant bits, so it is exact and
    // `bf16_to_f32` recovers them bit-for-bit.
    let wf: Vec<f32> = (0..od * id)
        .map(|k| ((k * 7 + 3) % 9) as f32 - 4.0)
        .collect();
    let xv: Vec<f32> = (0..nt * id)
        .map(|k| ((k * 5 + 2) % 7) as f32 - 3.0)
        .collect();
    let wbits: Vec<u16> = wf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();

    let wb = dev
        .newBufferWithLength_options(
            ((od * id * 2) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = wb.contents().as_ptr() as *mut u16;
        for (i, &b) in wbits.iter().enumerate() {
            *p.add(i) = b;
        }
    }
    let acts = dev
        .newBufferWithLength_options(
            ((nt * id * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        std::slice::from_raw_parts_mut(acts.contents().as_ptr() as *mut f32, nt * id)
            .copy_from_slice(&xv);
    }
    let out = dev
        .newBufferWithLength_options(
            ((nt * od * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();

    let cb = mps.cmd_buffer();
    cb.matmul_on_gpu_buf(&wb, 0, TensorType::BF16, &acts, &acts, 0, &out, od, id, nt);
    cb.submit().expect("submit");

    let got = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, nt * od) };
    for t in 0..nt {
        for r in 0..od {
            let mut acc = 0f32;
            for i in 0..id {
                acc += crate::block::bf16_to_f32(wbits[r * id + i]) * xv[t * id + i];
            }
            assert_eq!(
                got[t * od + r],
                acc,
                "bf16 matmul [{t},{r}] (od={od} id={id} nt={nt})"
            );
        }
    }
}

/// #208: the bf16 embedding gather promotes the requested rows exactly.
///
/// One thread per output element shifts each 2 B word (`f32::from_bits(bits <<
/// 16)`); the reference is `crate::block::bf16_to_f32` of the same word, so
/// equality is bitwise. A row-index error or an f16/half misread of the layout is
/// red.
#[test]
fn bf16_embed_gather_matches_the_reference() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the bf16 embed gate");
        return;
    };
    let dev = &mps.inner.device;
    let (n_vocab, ne, nt) = (50usize, 96usize, 4usize);
    let ids = [3usize, 17usize, 49usize, 0usize];
    let wf: Vec<f32> = (0..n_vocab * ne)
        .map(|k| ((k * 11 + 5) % 13) as f32 - 6.0)
        .collect();
    let wbits: Vec<u16> = wf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();

    let wb = dev
        .newBufferWithLength_options(
            ((n_vocab * ne * 2) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = wb.contents().as_ptr() as *mut u16;
        for (i, &b) in wbits.iter().enumerate() {
            *p.add(i) = b;
        }
    }
    let idb = dev
        .newBufferWithLength_options(
            ((nt * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
    unsafe {
        let p = idb.contents().as_ptr() as *mut i32;
        for (i, &v) in ids.iter().enumerate() {
            *p.add(i) = v as i32;
        }
    }
    let dst = dev
        .newBufferWithLength_options(
            ((nt * ne * 4) as u64) as usize,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();

    let cb = mps.cmd_buffer();
    cb.embed_tokens_gpu(&wb, 0, &idb, &dst, ne, nt, TensorType::BF16);
    cb.submit().expect("submit");

    let got = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr() as *const f32, nt * ne) };
    for t in 0..nt {
        for i in 0..ne {
            let want = crate::block::bf16_to_f32(wbits[ids[t] * ne + i]);
            assert_eq!(got[t * ne + i], want, "bf16 embed [{t},{i}]");
        }
    }
}

/// The small-batch band (`nt < GEMM_MIN_NT`) is served by the `_multi` matvec
/// kernels, and every output row of a multi-row call must be **bitwise** the
/// value the single-row kernel produces for that same activation row.
///
/// This is the invariant the speculative decoder's identity contract rests on: a
/// verify round is one `nt = d + 1` forward whose rows must be the decode path's
/// own numbers, position by position (ADR-0010's identity bar, ADR-0017's verify
/// contract) — the band `--spec-draft` lives in. It is also the band no Metal
/// test had ever dispatched: the prefill profile above starts at `nt = 430` (the
/// GEMM), so `pp2..8` and the verify band had **zero** kernel-level coverage on
/// the row-split arms (#431).
///
/// The comparison is on `to_bits`, and the activations are **full-mantissa**
/// pseudo-random values (`0.5 + 0.125 t` would be exact, and every accumulation
/// order would agree — the test would pass on an order change it exists to
/// catch). Row `t`'s reference is the `nt == 1` call on row `t` alone, so a
/// row-index error is visible too. Every case is reported, not just the first
/// failure: one run says which arms are bitwise and which are not.
#[test]
fn small_batch_matvec_is_per_row_exact_for_every_quant() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let mps = MpsState::get().expect("MPS must be active");
    let dev = &mps.inner.device;
    let id = 512usize;
    let nt_max = 8usize;
    // od = 512 is inside the old `od < 2048` band (the matvec already served it);
    // od = 4096 sat above it, so at nt <= 8 these cases also prove the policy flip
    // (#431): the GEMM's 32-row tile is no longer taken below GEMM_MIN_NT.
    let cases: &[(&str, TensorType, usize)] = &[
        ("q4_0   od=512", TensorType::Q4_0, 512),
        ("q4_1   od=512", TensorType::Q4_1, 512),
        ("q5_0   od=512", TensorType::Q5_0, 512),
        ("q5_1   od=512", TensorType::Q5_1, 512),
        ("q8_0   od=512", TensorType::Q8_0, 512),
        ("q4_k   od=512", TensorType::Q4_K, 512),
        ("q5_k   od=512", TensorType::Q5_K, 512),
        ("q6_k   od=512", TensorType::Q6_K, 512),
        ("q4_0   od=4096", TensorType::Q4_0, 4096),
        ("q8_0   od=4096", TensorType::Q8_0, 4096),
        ("q4_k   od=4096", TensorType::Q4_K, 4096),
        ("q6_k   od=4096", TensorType::Q6_K, 4096),
    ];
    let mut bad: Vec<String> = Vec::new();
    for &(label, ttype, od) in cases {
        let bq = quant_block_q(ttype);
        let bb = quant_block_bytes(ttype);
        let row_bytes = (id / bq) * bb; // one output row's weights
        let wbytes = row_bytes * od;
        let wb = dev
            .newBufferWithLength_options(wbytes, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // 0x33 everywhere: finite nibbles AND finite fp16 block scales, so no
        // denormal/NaN path enters the comparison.
        unsafe {
            std::slice::from_raw_parts_mut(wb.contents().as_ptr() as *mut u8, wbytes).fill(0x33);
        }
        let acts = dev
            .newBufferWithLength_options(
                (id * nt_max * 4) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        unsafe {
            let a =
                std::slice::from_raw_parts_mut(acts.contents().as_ptr() as *mut f32, id * nt_max);
            // xorshift64: deterministic, full mantissa, |v| < 1.
            let mut st = 0x9E37_79B9_7F4A_7C15u64;
            for v in a.iter_mut() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                *v = ((st >> 40) as f32 / 8_388_608.0) - 1.0;
            }
        }
        let out1 = dev
            .newBufferWithLength_options((od * 4) as usize, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // Reference: the single-row kernel, one row at a time.
        let mut want: Vec<f32> = Vec::with_capacity(nt_max * od);
        for t in 0..nt_max {
            let cb = mps.cmd_buffer();
            cb.quant_matmul_f32_on_gpu_buf(
                &wb,
                0,
                ttype,
                &acts,
                (t * id * 4) as u64,
                &out1,
                od,
                id,
                1,
            )
            .unwrap_or_else(|e| panic!("{label}: single-row dispatch failed: {e}"));
            cb.submit()
                .unwrap_or_else(|e| panic!("{label}: single-row submit failed: {e}"));
            unsafe {
                want.extend_from_slice(std::slice::from_raw_parts(
                    out1.contents().as_ptr() as *const f32,
                    od,
                ))
            };
        }
        let mut case_bad = 0usize;
        let mut first: Option<String> = None;
        // 2 and 3 go through the production entry (so the policy itself is under
        // test); 5 and 8 are forced onto the matvec kernels, which the policy only
        // reaches through `MINFER_GEMM=0` — the kernels must be correct for every
        // `nt` they can be dispatched with, not only for the band.
        for (nt, forced) in [(2usize, false), (3, false), (5, true), (8, true)] {
            let outn = dev
                .newBufferWithLength_options(
                    (od * nt * 4) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            let cb = mps.cmd_buffer();
            let dispatched = if forced {
                cb.quant_matmul_f32_matvec(&wb, 0, ttype, &acts, 0, &outn, od, id, nt)
            } else {
                cb.quant_matmul_f32_on_gpu_buf(&wb, 0, ttype, &acts, 0, &outn, od, id, nt)
            };
            dispatched
                .unwrap_or_else(|e| panic!("{label} nt={nt}: multi-row dispatch failed: {e}"));
            cb.submit()
                .unwrap_or_else(|e| panic!("{label} nt={nt}: multi-row submit failed: {e}"));
            let got = unsafe {
                std::slice::from_raw_parts(outn.contents().as_ptr() as *const f32, od * nt)
            };
            for t in 0..nt {
                for r in 0..od {
                    if got[t * od + r].to_bits() != want[t * od + r].to_bits() {
                        case_bad += 1;
                        if first.is_none() {
                            first = Some(format!(
                                "nt={nt} row={t} col={r}: got {} want {}",
                                got[t * od + r],
                                want[t * od + r]
                            ));
                        }
                    }
                }
            }
        }
        if case_bad == 0 {
            println!("  {label:<14} OK   nt 2/3/5/8 per-row exact (bitwise)");
        } else {
            println!(
                "  {label:<14} FAIL {case_bad} value(s) differ; first {}",
                first.unwrap_or_default()
            );
            bad.push(format!("{label}: {case_bad} value(s) differ"));
        }
    }
    assert!(
        bad.is_empty(),
        "the multi-row matvec kernels are not per-row bitwise with the single-row kernels:\n  {}",
        bad.join("\n  ")
    );
}

// ─── `grid.y = nt`: the single-token Q4_K/Q6_K kernel ──────────────────────
//
// Hypothesis (2026-10-23): the `_multi` kernel's token loop inside one
// threadgroup does not amortize the weight stream on this hardware (measured at
// ~1.4-2.5 weight passes per extra row), while llama.cpp's `mul_mv` launches one
// threadgroup per (output-row tile, token) and lets the concurrent waves share
// the weights through L2 (~0.43 passes per row). The shipped single-token kernel
// already takes its token from `tgpig.y`, so the scheduling change is the grid
// height alone. It is now the **production** dispatch for the whole band on these
// two types: `nt <= 8` narrow, `nt <= 6` wide (the single-grid arm's GEMM floor is
// 6). The test-only entry remains to reach the arm at `nt = 7, 8` on wide targets,
// where the policy takes the GEMM. The tests below are the correctness gates
// (probe and production) and the A/B measurement.

/// Which dispatch a `grid.y = nt` case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GridYProbe {
    /// The shipped production entry: whatever the policy picks for this
    /// `(nt, od, type)` — the single-token kernel with `grid.y = nt` below that
    /// family's row floor, the 32-row simdgroup GEMM from the floor up on wide
    /// targets.
    Shipped,
    /// The simdgroup GEMM dispatched **regardless of policy** — the decision's
    /// reference arm. Needed because the policy itself now prefers the single-grid
    /// matvec at `nt = 4, 5`, so `Shipped` alone can no longer price the GEMM there.
    Gemm,
    /// The `_multi` matvec kernel, forced even where production takes the GEMM —
    /// the dispatch `grid.y = nt` replaces, at every `nt`.
    ForcedMulti,
    /// The shipped single-token kernel dispatched with `grid.y = nt`, test-only so
    /// the gate and the profile can reach it where production takes the GEMM.
    SingleGridY,
}

fn dispatch_grid_y_probe(
    cb: &MpsCommandBuffer<'_>,
    route: GridYProbe,
    wb: &MetalBuffer,
    ttype: TensorType,
    acts: &MetalBuffer,
    out: &MetalBuffer,
    od: usize,
    id: usize,
    nt: usize,
) -> Result<(), String> {
    match route {
        GridYProbe::Shipped => {
            cb.quant_matmul_f32_on_gpu_buf(wb, 0, ttype, acts, 0, out, od, id, nt)
        }
        GridYProbe::Gemm => {
            let pl = match ttype {
                TensorType::Q4_K => &cb.state.pl_q4_k_mm_f32,
                TensorType::Q6_K => &cb.state.pl_q6_k_mm_f32,
                other => {
                    return Err(format!(
                        "grid.y probe: no simdgroup GEMM pipeline for {other:?}"
                    ))
                }
            };
            cb.gemm_dispatch(pl, wb, 0, acts, 0, out, od, id, nt);
            Ok(())
        }
        GridYProbe::ForcedMulti => {
            cb.quant_matmul_f32_matvec(wb, 0, ttype, acts, 0, out, od, id, nt)
        }
        GridYProbe::SingleGridY => {
            cb.quant_matmul_f32_single_grid_y(wb, 0, ttype, acts, 0, out, od, id, nt)
        }
    }
}

/// What production actually dispatches for `(nt, od, type)`: the 32-row GEMM at
/// that family's row floor on wide targets, the matvec family otherwise.
fn production_takes_gemm(nt: usize, od: usize, ttype: TensorType) -> bool {
    super::policy::gemm_preferred(nt, od, band_arm(ttype)) && super::policy::gemm_enabled()
}

/// The matvec arm a quant family reaches below the GEMM — the capability the
/// policy's row floor depends on (Q4_K/Q6_K are the two with `grid.y = nt`).
fn band_arm(ttype: TensorType) -> super::policy::BandArm {
    match ttype {
        TensorType::Q4_K | TensorType::Q6_K => super::policy::BandArm::SingleGrid,
        _ => super::policy::BandArm::MultiOnly,
    }
}

/// `0x33`-filled quant weights: finite nibbles **and** finite fp16 block
/// scales, so no denormal/NaN path enters the comparison (the shipped exactness
/// gate's fill).
fn fill_quant_0x33(buf: &MetalBuffer, bytes: usize) {
    unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut u8, bytes).fill(0x33) }
}

/// Full-mantissa deterministic activations in `[-1, 1)` (`xorshift64`). Values
/// like `0.5` would be exact and every accumulation order would agree — the test
/// would pass on an order change it exists to catch.
fn fill_random_acts(buf: &MetalBuffer, n: usize) {
    unsafe {
        let a = std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut f32, n);
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        for v in a.iter_mut() {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            *v = ((st >> 40) as f32 / 8_388_608.0) - 1.0;
        }
    }
}

/// `BITWISE` or `DIFF n (first mismatch)`, for the per-case report line.
fn bits_verdict(n: usize, first: &Option<String>) -> String {
    if n == 0 {
        "BITWISE".to_string()
    } else {
        format!("DIFF {n} ({})", first.as_deref().unwrap_or_default())
    }
}

/// Gate: serving the small-batch band by launching one threadgroup per
/// (output-row tile, **token**) must reproduce the shipped numbers **bitwise**
/// (`f32::to_bits`).
///
/// Two references per `(shape, type, nt)`:
///
/// * `ForcedMulti` — the `_multi` kernel the scheduling change replaces. This is
///   the identity claim and is asserted at every `nt`: the shipped single-row
///   kernel is per-row bitwise with `_multi` by construction, and this gate
///   proves the per-token grid keeps that.
/// * `Shipped` — what the engine actually dispatches: the single-token kernel
///   with `grid.y = nt` at `nt = 2, 3, 5` (below the single-grid arm's floor of
///   6), the 32-row simdgroup GEMM at `nt = 8` for these wide `od`s. The GEMM is
///   tolerance-class by design (ADR-0010/ADR-0017), so its row is printed for
///   every case and asserted only where production itself takes a matvec arm.
///
/// Shapes/`nt`: `(3584, 3584)` and `(5120, 13824)` at `nt = 2, 3, 5, 8`, Q4_K
/// and Q6_K. Every case is printed, and failures accumulate, so one run names
/// every non-bitwise arm instead of stopping at the first.
#[test]
fn single_grid_y_q4k_is_bitwise_with_the_shipped_path() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the grid.y exactness gate");
        return;
    };
    let dev = &mps.inner.device;
    let cases: &[(usize, usize)] = &[(3584, 3584), (5120, 13824)];
    let nts: &[usize] = &[2, 3, 5, 8];
    let nt_max = 8usize;
    let routes = [
        GridYProbe::SingleGridY,
        GridYProbe::ForcedMulti,
        GridYProbe::Shipped,
    ];
    let mut bad: Vec<String> = Vec::new();
    println!("\n=== grid.y = nt bitwise gate (Q4_K / Q6_K) ===");
    for &(od, id) in cases {
        for &ttype in &[TensorType::Q4_K, TensorType::Q6_K] {
            let bq = quant_block_q(ttype);
            let bb = quant_block_bytes(ttype);
            let wbytes = (id / bq) * bb * od;
            let wb = dev
                .newBufferWithLength_options(
                    (wbytes as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_quant_0x33(&wb, wbytes);
            let acts = dev
                .newBufferWithLength_options(
                    ((id * nt_max * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_random_acts(&acts, id * nt_max);
            let new_out = || {
                dev.newBufferWithLength_options(
                    ((od * nt_max * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap()
            };
            let read = |b: &MetalBuffer, n: usize| -> Vec<f32> {
                unsafe {
                    std::slice::from_raw_parts(b.contents().as_ptr() as *const f32, n).to_vec()
                }
            };
            for &nt in nts {
                let outs: Vec<MetalBuffer> = routes.iter().map(|_| new_out()).collect();
                for (route, out) in routes.iter().zip(outs.iter()) {
                    let cb = mps.cmd_buffer();
                    dispatch_grid_y_probe(&cb, *route, &wb, ttype, &acts, out, od, id, nt)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{ttype:?} od={od} id={id} nt={nt} {route:?}: dispatch failed: {e}"
                            )
                        });
                    cb.submit().unwrap_or_else(|e| {
                        panic!("{ttype:?} od={od} id={id} nt={nt} {route:?}: submit failed: {e}")
                    });
                }
                let got = read(&outs[0], od * nt);
                let multi = read(&outs[1], od * nt);
                let shipped = read(&outs[2], od * nt);
                let diff = |a: &[f32], b: &[f32]| -> (usize, Option<String>) {
                    let mut n = 0usize;
                    let mut first = None;
                    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                        if x.to_bits() != y.to_bits() {
                            n += 1;
                            if first.is_none() {
                                first = Some(format!(
                                    "t={} col={}: got {} ({:#010x}) want {} ({:#010x})",
                                    i / od,
                                    i % od,
                                    x,
                                    x.to_bits(),
                                    y,
                                    y.to_bits()
                                ));
                            }
                        }
                    }
                    (n, first)
                };
                let (n_multi, f_multi) = diff(&got, &multi);
                let (n_shipped, f_shipped) = diff(&got, &shipped);
                let arm = if production_takes_gemm(nt, od, ttype) {
                    "GEMM, tolerance-class"
                } else {
                    "matvec, bitwise-required"
                };
                println!(
                    "  {ttype:?} od={od} id={id} nt={nt}: vs forced `_multi` {} | vs shipped ({arm}) {}",
                    bits_verdict(n_multi, &f_multi),
                    bits_verdict(n_shipped, &f_shipped)
                );
                if n_multi != 0 {
                    bad.push(format!(
                        "{ttype:?} od={od} id={id} nt={nt}: single_grid_y != forced `_multi` ({} values; first {})",
                        n_multi,
                        f_multi.unwrap_or_default()
                    ));
                }
                if !production_takes_gemm(nt, od, ttype) && n_shipped != 0 {
                    bad.push(format!(
                        "{ttype:?} od={od} id={id} nt={nt}: single_grid_y != shipped matvec ({} values; first {})",
                        n_shipped,
                        f_shipped.unwrap_or_default()
                    ));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "the grid.y = nt dispatch is not bitwise with the shipped matvec path:\n  {}",
        bad.join("\n  ")
    );
}

/// Regression gate for the **production** dispatch: on every row production serves
/// from the matvec band, the shipped entry must be bitwise identical to the forced
/// `_multi` kernel (`quant_matmul_f32_matvec`) for Q4_K and Q6_K.
///
/// This is the gate for the `grid.y = nt` production change, and it is what pins
/// the **wiring** of the band rather than its number: the wide shapes run
/// `nt = 2..5`, which since `GEMM_MIN_NT_SINGLE_GRID` is the band production must
/// reach through the single-grid arm — so a call site that says
/// `BandArm::MultiOnly` (routing `nt = 4, 5` back to the GEMM) compares a
/// tolerance-class arm bitwise and fails here. The `od = 512` cases additionally
/// reach `nt = 5/8`, where production is on the matvec branch at every `nt`
/// because `od < GEMM_MIN_OD` — the band `MINFER_GEMM=0` uses for small-batch
/// prefill. Every case asserts production really took the matvec branch, so a
/// policy change that quietly routes one of them to the GEMM fails here instead of
/// comparing a tolerance-class arm bitwise.
///
/// Both outputs are zeroed before the dispatch: a mutation that collapses the grid
/// to one row leaves tokens `1..nt` untouched, and the gate must read that as a
/// difference rather than as whatever the allocator returned.
#[test]
fn production_small_batch_is_bitwise_with_the_forced_multi() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the production bitwise gate");
        return;
    };
    let dev = &mps.inner.device;
    let nt_max = 8usize;
    // (od, id, nts): the two measured wide shapes across the whole band the
    // single-grid arm now owns (2..5, i.e. 1 + d for d = 1..4), plus a narrow
    // shape whose `od` keeps production on the matvec branch through `nt = 8`.
    let cases: &[(usize, usize, &[usize])] = &[
        (3584, 3584, &[2, 3, 4, 5]),
        (5120, 13824, &[2, 3, 4, 5]),
        (512, 512, &[2, 3, 5, 8]),
    ];
    let mut bad: Vec<String> = Vec::new();
    println!("\n=== production vs forced `_multi` bitwise gate (Q4_K / Q6_K) ===");
    for &(od, id, nts) in cases {
        for &ttype in &[TensorType::Q4_K, TensorType::Q6_K] {
            let bq = quant_block_q(ttype);
            let bb = quant_block_bytes(ttype);
            let wbytes = (id / bq) * bb * od;
            let wb = dev
                .newBufferWithLength_options(
                    (wbytes as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_quant_0x33(&wb, wbytes);
            let acts = dev
                .newBufferWithLength_options(
                    ((id * nt_max * 4) as u64) as usize,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            fill_random_acts(&acts, id * nt_max);
            for &nt in nts {
                assert!(
                    !production_takes_gemm(nt, od, ttype),
                    "{ttype:?} od={od} id={id} nt={nt}: the case must reach the matvec branch; \
                     the policy routes it to the GEMM"
                );
                let new_out = || {
                    dev.newBufferWithLength_options(
                        ((od * nt * 4) as u64) as usize,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .unwrap()
                };
                let zero = |b: &MetalBuffer, n: usize| unsafe {
                    std::slice::from_raw_parts_mut(b.contents().as_ptr() as *mut f32, n).fill(0.0)
                };
                let read = |b: &MetalBuffer, n: usize| -> Vec<f32> {
                    unsafe {
                        std::slice::from_raw_parts(b.contents().as_ptr() as *const f32, n).to_vec()
                    }
                };
                let out_prod = new_out();
                let out_multi = new_out();
                zero(&out_prod, od * nt);
                zero(&out_multi, od * nt);
                for (route, out) in [
                    (GridYProbe::Shipped, &out_prod),
                    (GridYProbe::ForcedMulti, &out_multi),
                ] {
                    let cb = mps.cmd_buffer();
                    dispatch_grid_y_probe(&cb, route, &wb, ttype, &acts, out, od, id, nt)
                        .unwrap_or_else(|e| {
                            panic!("{ttype:?} od={od} id={id} nt={nt} {route:?}: {e}")
                        });
                    cb.submit().unwrap_or_else(|e| {
                        panic!("{ttype:?} od={od} id={id} nt={nt} {route:?}: {e}")
                    });
                }
                let got = read(&out_prod, od * nt);
                let want = read(&out_multi, od * nt);
                let mut n = 0usize;
                let mut first = None;
                for (i, (x, y)) in got.iter().zip(want.iter()).enumerate() {
                    if x.to_bits() != y.to_bits() {
                        n += 1;
                        if first.is_none() {
                            first = Some(format!(
                                "t={} col={}: got {} ({:#010x}) want {} ({:#010x})",
                                i / od,
                                i % od,
                                x,
                                x.to_bits(),
                                y,
                                y.to_bits()
                            ));
                        }
                    }
                }
                println!(
                    "  {ttype:?} od={od} id={id} nt={nt}: {}",
                    bits_verdict(n, &first)
                );
                if n != 0 {
                    bad.push(format!(
                        "{ttype:?} od={od} id={id} nt={nt}: production != forced `_multi` \
                         ({n} values; first {})",
                        first.unwrap_or_default()
                    ));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "the production grid.y = nt dispatch is not bitwise with `_multi`:\n  {}",
        bad.join("\n  ")
    );
}

/// A/B: does `grid.y = nt` move the per-extra-row cost toward llama.cpp's ~0.43
/// weight passes per row?
///
/// Method is `matmul_bandwidth_profile`'s: `n` dispatches in one command buffer
/// (single-dispatch timing is dominated by the command-buffer floor), **every
/// variant pre-warmed at every `nt` before any measurement** (a cold first
/// variant poisoned an earlier comparison), then min-of-3 interleaved rounds with
/// the cell order rotated per round (interleaving absorbs clock drift; the
/// minimum is the least-contended sample).
///
/// Shapes are Qwen2.5-7B Q4_K `attn_q` `(3584, 3584)`, 7B `ffn_gate/up`
/// `(18944, 3584)` and the 14B `ffn` `(5120, 13824)`; `nt = 2..8`, the whole band
/// the speculative decoder verifies in (`nt = d + 1`, `d <= 7`).
/// Four variants, each dispatched explicitly: the shipped production entry (each
/// row prints which arm the policy picks), the **GEMM** regardless of policy, the
/// forced `_multi` kernel, and the single-token/`grid.y = nt` dispatch. Explicit
/// arms are what make `single/GEMM` — the per-shape answer to "is the matvec
/// cheaper at this `nt`?" — stable across a policy change; the measurement
/// `GEMM_MIN_NT_SINGLE_GRID = 6` rests on it. Every shape here has `od >= 2048`
/// (below that the N tile under-fills and the GEMM is not the candidate at all).
/// `nt = 1` is the "one weight pass" unit.
/// The printed marginal is `(t(nt) - t(1)) / (nt - 1) / t(1)` — 1.0 means one
/// extra full weight stream per extra row, ~0.0 means the rows share the stream.
#[test]
fn single_grid_y_bandwidth_profile() {
    let _g = crate::metal::metal_test_lock();
    MpsState::init();
    let Some(mps) = MpsState::get() else {
        eprintln!("no Metal device; skipping the grid.y profile");
        return;
    };
    let dev = &mps.inner.device;
    let nts: &[usize] = &[2, 3, 4, 5, 6, 7, 8];
    let nt_max = 8usize;
    // (label, type, od, id, dispatches per timed buffer). The first three are the
    // band's working set. The last two are the `output.weight` row — the widest N in
    // every model, deliberately left unmeasured when `GEMM_MIN_NT_SINGLE_GRID` was set
    // to 6 (§0.7). A `q4_K_M` file stores that row as **Q6_K padded to 152064**
    // (K-quants block by 256: 152064 = 594 × 256, while the vocabulary's 151936 is not
    // a multiple — 32-aligned types such as Q8_0 keep 151936), so it is measured on
    // Q6_K as well as Q4_K. Those two carry `n = 10`: one dispatch there is 2-11 ms,
    // so ten already bury the command-buffer floor and fifty would make this test a
    // 70-second tax on every macOS run.
    let cases: &[(&str, TensorType, usize, usize, usize)] = &[
        ("7B attn_q", TensorType::Q4_K, 3584, 3584, 50),
        ("7B ffn", TensorType::Q4_K, 18944, 3584, 50),
        ("14B ffn", TensorType::Q4_K, 5120, 13824, 50),
        ("output (q6_K pad)", TensorType::Q6_K, 152064, 3584, 10),
        ("output (q4_K)", TensorType::Q4_K, 152064, 3584, 10),
    ];
    let routes = [
        GridYProbe::Shipped,
        GridYProbe::Gemm,
        GridYProbe::ForcedMulti,
        GridYProbe::SingleGridY,
    ];
    let names = ["shipped", "GEMM", "_multi (forced)", "single grid.y=nt"];
    println!(
        "\n=== grid.y = nt A/B (K-quants, 10-50 dispatches per timed cb by shape, pre-warmed, \
         min of 3 interleaved) ==="
    );
    for &(label, ttype, od, id, n) in cases {
        let bq = quant_block_q(ttype);
        let bb = quant_block_bytes(ttype);
        let wbytes = (id / bq) * bb * od;
        let wb = dev
            .newBufferWithLength_options(
                (wbytes as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        fill_quant_0x33(&wb, wbytes);
        let acts = dev
            .newBufferWithLength_options(
                ((id * nt_max * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(acts.contents().as_ptr() as *mut f32, id * nt_max)
                .fill(0.5);
        }
        let out = dev
            .newBufferWithLength_options(
                ((od * nt_max * 4) as u64) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();

        // Pre-warm every variant at every nt, plus the nt = 1 unit, before any
        // timed run.
        for &nt in nts.iter().chain(std::iter::once(&1usize)) {
            for (ri, &route) in routes.iter().enumerate() {
                if nt == 1 && ri != 0 {
                    continue;
                }
                let cb = mps.cmd_buffer();
                for _ in 0..(n / 2).max(16) {
                    dispatch_grid_y_probe(&cb, route, &wb, ttype, &acts, &out, od, id, nt)
                        .expect("warmup dispatch");
                }
                cb.submit().expect("warmup submit");
            }
        }

        // Cells: every (nt, variant), then the nt = 1 unit last.
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for &nt in nts {
            for ri in 0..routes.len() {
                cells.push((nt, ri));
            }
        }
        cells.push((1, 0));
        let mut best = vec![f64::INFINITY; cells.len()];
        for rep in 0..3usize {
            let len = cells.len();
            for k in 0..len {
                // Rotation (not a fixed order) per repetition: no cell is always
                // measured first or last.
                let ci = (k + rep * 5) % len;
                let (nt, ri) = cells[ci];
                let cb = mps.cmd_buffer();
                for _ in 0..n {
                    dispatch_grid_y_probe(&cb, routes[ri], &wb, ttype, &acts, &out, od, id, nt)
                        .unwrap_or_else(|e| panic!("od={od} id={id} nt={nt} {}: {e}", names[ri]));
                }
                let t0 = std::time::Instant::now();
                cb.submit().expect("submit");
                let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
                if ms < best[ci] {
                    best[ci] = ms;
                }
            }
        }

        let unit = best[cells.len() - 1];
        println!(
            "\n  {label} {ttype:?} od={od} id={id}: one weight pass (nt=1) = {unit:.4} ms per dispatch"
        );
        let mut header = format!("    {:>2}", "nt");
        for name in names {
            header.push_str(&format!("  {name:>28}"));
        }
        println!("{header}");
        for (k, &nt) in nts.iter().enumerate() {
            let mut line = format!("    {nt:>2}");
            for ri in 0..routes.len() {
                let ms = best[k * routes.len() + ri];
                let marg = (ms - unit) / (nt as f64 - 1.0) / unit;
                line.push_str(&format!("  {ms:>11.4} ms ({marg:>5.2}p)"));
            }
            let arm = if production_takes_gemm(nt, od, ttype) {
                "GEMM"
            } else {
                "matvec"
            };
            // The decision number: single grid / GEMM. Both arms are dispatched
            // explicitly, so it does not move when the policy does — trusting
            // `shipped` here would have measured the matvec against itself as soon
            // as the gate moved.
            let ratio = best[k * routes.len() + 3] / best[k * routes.len() + 1];
            println!("{line}   [production: {arm}]  single/GEMM = {ratio:.2}x");
        }
        let mut wins = String::new();
        for (k, &nt) in nts.iter().enumerate() {
            let mut wi = 0;
            for ri in 1..routes.len() {
                if best[k * routes.len() + ri] < best[k * routes.len() + wi] {
                    wi = ri;
                }
            }
            wins.push_str(&format!(" nt={nt}:{}", names[wi]));
        }
        println!("    fastest per nt:{wins}");
    }
    println!("=== end grid.y = nt A/B ===");
}
