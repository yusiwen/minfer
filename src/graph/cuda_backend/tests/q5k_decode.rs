//! #1110: Q5_K `nt == 1` decode v1/v2 shape table and its tolerance class.
//!
//! The v1 (`q5_k_q8_mmvq`, 32-element sub-blocks, `id/32` active lanes) and v2
//! (`q5_k_q8_mmvq_v2`, 64-element pairs, `id/64` active lanes) kernels compute
//! the same dequantized dot product; they differ only in the lane mapping and
//! the float accumulation order. On GB10 the v1 kernel wins while v2's pair
//! count under-fills a 256-thread block (`id <= 8192`), and the v2 kernel wins
//! on the 7B `ffn_down` shape (id 18944). Three layers:
//!
//! - the pure shape table pinned on both sides of every real shape and the
//!   threshold edge (no device needed);
//! - direct v1-vs-v2 kernel differentials at the real decode shapes: both
//!   kernels run on the same registered weight and activation row, must differ
//!   somewhere, and must stay inside the accumulation-order tolerance;
//! - a real-model tolerance gate on the cached Qwen3-0.6B Q5_K_M: the default
//!   shape table must equal the forced-v1 arm bitwise and stay within the
//!   named logit tolerance of the forced-v2 arm, with greedy agreement.

use super::*;
use crate::cuda::CudaState;
use crate::graph::kvformat::KvFormat;
use crate::models::qwen3::graph::Qwen3Graph;
use crate::models::qwen3::Qwen3Model;
use crate::models::Device;

/// Restores the production Q5_K shape table when the differential ends
/// (including on panic).
struct ForceGuard;

impl ForceGuard {
    fn set(mode: u8) -> Self {
        CudaState::set_q5k_kernel_force_for_test(mode);
        Self
    }
}

impl Drop for ForceGuard {
    fn drop(&mut self) {
        CudaState::set_q5k_kernel_force_for_test(0);
    }
}

fn argmax(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best as u32
}

fn cached_qwen3_q5km_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    let mut p = std::path::PathBuf::from(home);
    p.push(".cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF");
    p.push("qwen3-0.6b-q5_k_m.gguf");
    p.exists().then_some(p)
}

/// #1110: pure Q5_K decode shape table. Real shapes are the (od, id) pairs the
/// two cached Q5_K_M decode graphs actually launch (7B: 42 at od=3584 /
/// 14 at od=512 / 14 at od=4608 / 56 at od=18944, all id=3584, plus the 14
/// homogeneous-layer `ffn_down` at od=3584 id=18944; Qwen3: id 1024/2048/3072).
#[test]
fn cuda_q5k_decode_shape_table() {
    assert_eq!(CudaState::Q5K_V1_MAX_ID, 8192);
    for (od, id, want_v1) in [
        // 7B Q5_K_M: all id=3584 shapes are under-filled at v2's 56 lanes.
        (512usize, 3584usize, true),
        (3584, 3584, true),
        (4608, 3584, true), // fused qkv, homogeneous layers
        (18944, 3584, true),
        // 7B homogeneous-layer ffn_down: id 18944 → 296 v2 pairs; v2 wins.
        (3584, 18944, false),
        // Qwen3-0.6B Q5_K_M: ids 1024/2048/3072 all stay on v1.
        (1024, 1024, true),
        (1024, 2048, true),
        (1024, 3072, true),
        (2048, 1024, true),
        (4096, 1024, true), // fused qkv, homogeneous layers
        (6144, 1024, true), // fused gate+up
        // Threshold edges: exactly 8192 is v1; the next 256-multiple is v2.
        (3584, 8192, true),
        (3584, 8448, false),
        (512, 18944, false),
        // Partial tails require v1 on both sides of the threshold.
        (3584, 2176, true),
        (3584, 3104, true),
        (3584, 8224, true),
    ] {
        assert_eq!(
            CudaState::q5k_decode_uses_v1(id),
            want_v1,
            "q5_K v1 selection for od={od} id={id}"
        );
    }
    // #1110 is a Q5_K-only table: the shared K-quant v2 gate (q4_K / q6_K)
    // must keep selecting v2 at the same ids (7B q4_K/q6_K shapes id 3584 and
    // 18944, partial tail 3104 unchanged).
    assert!(
        CudaState::mmvq_v2(3584),
        "q4_K/q6_K v2 gate must stay unchanged at id 3584"
    );
    assert!(
        CudaState::mmvq_v2(18944),
        "q4_K/q6_K v2 gate must stay unchanged at id 18944"
    );
    assert!(
        !CudaState::mmvq_v2(3104),
        "q4_K/q6_K v2 gate must still require full 256-element super-blocks"
    );
}

/// #1110: direct v1-vs-v2 kernel differentials at the real decode shapes. The
/// two kernels share the quantization and the integer dp4a dot; only the lane
/// grouping and the float reduction order differ, so the output must stay
/// inside a tight accumulation-order bound while not being bitwise-identical.
#[test]
fn cuda_q5k_decode_v1_v2_kernel_tolerance() {
    use super::mmvq_gate::{gen_q5k, gen_xs};
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    // Issue #188: direct `cb.state.*` calls must land on this backend's stream
    // so the following copy_to_host waits on them; serialize against the other
    // MMVQ parity tests (shared scratch).
    let _bound = cb.bind();
    let _guard = CudaState::model_load_guard();

    let shapes = [
        (512usize, 3584usize), // 7B attn_k / attn_v
        (3584, 3584),          // 7B q / o
        (4608, 3584),          // 7B fused qkv
        (18944, 3584),         // 7B gate / up
        (3584, 18944),         // 7B ffn_down (v2 winner)
        (1024, 1024),          // Qwen3 k / v
        (1024, 3072),          // Qwen3 ffn_down
        (4096, 1024),          // Qwen3 fused qkv
        (6144, 1024),          // Qwen3 fused gate+up
    ];
    for (k, (od, id)) in shapes.into_iter().enumerate() {
        let wb = gen_q5k(od, id, 0x1110_0000 + k as u64);
        let name = format!("m1110_q5k_{k}");
        cb.state.register_weight(&name, &wb);
        let wptr = cb.state.get_weight_ptr(&name).unwrap();
        let xs = gen_xs(id, 0xA111_0000 + k as u64);
        let xb = cb.alloc_buffer(id);
        cb.write_host(xb, &xs).unwrap();

        let mut outs = Vec::with_capacity(2);
        for mode in [1u8, 2u8] {
            let _force = ForceGuard::set(mode);
            let ob = cb.alloc_buffer(od);
            cb.state.q5_k_decode_mmvq(
                wptr,
                cb.ptr_of(xb).unwrap(),
                cb.ptr_of(ob).unwrap(),
                od,
                id,
                1,
            );
            outs.push(cb.copy_to_host(ob).unwrap());
        }
        let (v1, v2) = (&outs[0], &outs[1]);
        let mut scale = 1e-9f32;
        let mut worst = 0f32;
        let mut differing = 0usize;
        for (a, b) in v1.iter().zip(v2) {
            scale = scale.max(a.abs()).max(b.abs());
            let d = (a - b).abs();
            if d > 0.0 {
                differing += 1;
            }
            worst = worst.max(d);
        }
        eprintln!(
            "[q5k v1/v2] od={od} id={id} max|Δ|={worst:.3e} rel={:.2e} differing={differing}/{od}",
            worst / scale
        );
        assert!(
            differing > 0,
            "od={od} id={id}: v1 and v2 produced identical rows; the force seam did not switch kernels"
        );
        // Measured 1.3-2.1e-7 relative (record 219); the q8-activation class
        // bound used by the parity test is 1e-2, so 1e-5 keeps a ~50x margin
        // while still catching any wrong-element or wrong-scale reduction.
        assert!(
            worst <= scale * 1e-5,
            "od={od} id={id}: v1-vs-v2 drift {worst} exceeds the accumulation-order bound {}",
            scale * 1e-5
        );
    }
}

/// #1110: real-model tolerance gate on the cached Qwen3-0.6B Q5_K_M (f16 KV).
/// The prompt is longer than 8 tokens, so prefill never touches the decode
/// MMVQ wrappers and the first logits come from the unchanged prefill path.
/// The default shape table must equal forced-v1 bitwise (all Qwen3 q5_K ids
/// are ≤ 8192), and forced-v2 (the baseline v2 kernels) must stay inside the
/// named accumulation-order tolerance with greedy agreement. A 128-token run
/// on the same model flips a near-tie at position 160 (margins 0.070 / 0.014
/// against a 0.324 local max |Δlogit|; record 219), so this is explicitly a
/// tolerance-class gate, never a bitwise-output claim.
#[test]
fn cuda_q5k_decode_real_model_tolerance() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let Some(path) = cached_qwen3_q5km_path() else {
        eprintln!("skipping: qwen3-0.6b q5_k_m not cached");
        return;
    };
    let _guard = CudaState::model_load_guard();
    let gguf = crate::gguf::load_gguf_model(&path).expect("parse GGUF");
    let tok = crate::tokenizer::Tokenizer::load(&gguf.parts[0].ctx).expect("tokenizer load");
    let ids = tok.encode(
        "The capital of France is a city in Europe, known for the Eiffel Tower and the Louvre Museum.",
    );
    assert!(
        ids.len() > 8,
        "prompt must exceed the nt 2..=8 multi-token arm so prefill is unchanged"
    );
    let nt = ids.len();
    let positions: Vec<usize> = (0..nt).collect();
    let steps = 8usize;
    let n_ctx = nt + steps + 8;

    let model = crate::models::load_model_configured(
        &gguf,
        "",
        crate::graph::offload::OffloadRequest::Default,
        Some("f16"),
    )
    .expect("load a #1110 tolerance gate engine");
    assert_eq!(
        model.device(),
        Device::Cuda,
        "the #1110 gate needs the CUDA path"
    );
    let q3: &Qwen3Model = model
        .as_any()
        .downcast_ref::<Qwen3Model>()
        .expect("qwen3 model");
    assert_eq!(
        q3.kv_format,
        KvFormat::F16,
        "this differential runs the f16 KV configuration"
    );

    fn generate(
        q3: &Qwen3Model,
        ids: &[u32],
        positions: &[usize],
        n_ctx: usize,
        steps: usize,
        force: u8,
    ) -> (Vec<u32>, Vec<Vec<f32>>) {
        let _force = ForceGuard::set(force);
        let mut cache = GraphCache::new();
        let mut logits = Qwen3Graph::forward_cached(q3, ids, positions, 1, n_ctx, &mut cache);
        let mut toks = Vec::with_capacity(steps);
        let mut rows = Vec::with_capacity(steps);
        for step in 0..steps {
            rows.push(logits.clone());
            let next = argmax(&logits);
            toks.push(next);
            if step + 1 < steps {
                logits = Qwen3Graph::forward_cached(
                    q3,
                    &[next],
                    &[ids.len() + step],
                    1,
                    n_ctx,
                    &mut cache,
                );
            }
        }
        (toks, rows)
    }

    let (toks_default, rows_default) = generate(q3, &ids, &positions, n_ctx, steps, 0);
    let (toks_v1, rows_v1) = generate(q3, &ids, &positions, n_ctx, steps, 1);
    let (toks_v2, rows_v2) = generate(q3, &ids, &positions, n_ctx, steps, 2);

    assert_eq!(
        rows_default, rows_v1,
        "the default shape table must be bitwise-equal to forced v1 on Qwen3 Q5_K_M (all ids <= 8192)"
    );
    assert_eq!(toks_default, toks_v1);
    assert_eq!(
        rows_default[0], rows_v2[0],
        "the first logits come from the unchanged prefill path and must agree bitwise"
    );
    let mut worst = 0f32;
    let mut worst_step = 0usize;
    let mut scale = 1e-9f32;
    for (i, (a, b)) in rows_default.iter().zip(&rows_v2).enumerate() {
        for (x, y) in a.iter().zip(b) {
            scale = scale.max(x.abs()).max(y.abs());
            let d = (x - y).abs();
            if d > worst {
                worst = d;
                worst_step = i;
            }
        }
    }
    let agree = toks_default
        .iter()
        .zip(&toks_v2)
        .filter(|(a, b)| a == b)
        .count();
    eprintln!(
        "[q5k real Qwen3 Q5_K_M] steps={steps} max|Δlogit|={worst:.4} at step {worst_step} \
         max|logit|={scale:.4} greedy_agree={agree}/{steps} default={toks_default:?} v2={toks_v2:?}"
    );
    assert_eq!(
        toks_default[0], toks_v2[0],
        "first token comes from the unchanged prefill and must agree"
    );
    assert!(
        worst <= 1.0,
        "v1-vs-v2 real-model logit drift {worst} exceeds the named accumulation-order class 1.0"
    );
    assert!(
        agree + 2 >= steps,
        "v1-vs-v2 real-model greedy agreement {agree}/{steps} fell below steps-2"
    );
}
