//! `#[cfg(test)] mod tests` for `src/models/weight_reg.rs` — extracted so a non-test
//! build does not parse it. See the parent module for the docs.
use super::*;

/// #167 acceptance: an f16 weight is registered **raw** (the F16 arm exists at all),
/// and it clears the NB-BT-only flag because no NB-BT producer can feed its
/// f32-activation GEMM. This is the decision half of the qwen3 f16 gap: before the
/// shared rule, the qwen3 loader's `else if` chain ended at F32 and answered `None`.
#[test]
fn f16_weights_are_registered_raw_and_clear_the_nb_bt_flag() {
    // A Qwen3-0.6B f16 `ffn_gate` is [in=1024, out=3072] → id=ne[0]=1024, od=ne[1]=3072.
    let (id, od) = (1024usize, 3072usize);
    assert_eq!(
        cuda_weight_reg(TensorType::F16, 2, od * id * 2, od, id, true, true),
        CudaWeightReg::Raw {
            q80_planes: false,
            clear_nb_bt_only: true,
            q4k_dsc: false,
        },
        "an f16 weight must register raw and clear the NB-BT-only flag"
    );
    // Positive control: the same call for a type no kernel reads answers None, so the
    // assertion above is not `Raw` for every input.
    assert_eq!(
        cuda_weight_reg(TensorType::I8, 2, 0, od, id, true, true),
        CudaWeightReg::None
    );
}

/// #208 (the CUDA half): a bf16 weight takes the **same** raw registration path the
/// f16 one does — F16 and BF16 are the crate's two 2 B/element dtypes and both must
/// clear the NB-BT-only flag, because neither GEMM consumes an NB-BT producer's
/// quantized stream. The pair with the f16 gate above is what keeps a future edit
/// from admitting one 2 B/element dtype and forgetting the other.
///
/// The Metal half is *not* covered here: it lives in each loader's inline
/// `matches!(ttype, F32 | F16 | BF16)` arm (landed with #208's Metal half, PR #323),
/// so a bf16 GGUF runs on Metal as well and this module stays the CUDA side's rule.
#[test]
fn bf16_weights_are_registered_raw_and_clear_the_nb_bt_flag() {
    // A Qwen3-0.6B bf16 `ffn_gate` is [in=1024, out=3072] → id=ne[0]=1024, od=ne[1]=3072.
    let (id, od) = (1024usize, 3072usize);
    assert_eq!(
        cuda_weight_reg(TensorType::BF16, 2, od * id * 2, od, id, true, true),
        CudaWeightReg::Raw {
            q80_planes: false,
            clear_nb_bt_only: true,
            q4k_dsc: false,
        },
        "a bf16 weight must register raw and clear the NB-BT-only flag"
    );
    // Positive control: the same call for a type no kernel reads answers None, so the
    // assertion above is not `Raw` for every input.
    assert_eq!(
        cuda_weight_reg(TensorType::I8, 2, 0, od, id, true, true),
        CudaWeightReg::None
    );
}

/// #167: the q4_K dsc plane is decided by the shared
/// [`crate::q4k_dsc::q4k_dsc_plane_admitted`] rule **and** the two r59 gates — each
/// half independently refused, so the plane gate cannot pass for the wrong reason.
#[test]
fn q4k_weights_register_the_dsc_plane_only_under_every_gate() {
    let (id, od) = (1024usize, 3072usize);
    let bytes = crate::q4k_dsc::q4k_dsc_payload_bytes(od, id).expect("whole super-blocks");
    let dsc = |t, rank, b, od, id, gates| match cuda_weight_reg(t, rank, b, od, id, gates, true) {
        CudaWeightReg::Raw { q4k_dsc, .. } => q4k_dsc,
        other => panic!("expected Raw, got {other:?}"),
    };
    // positive: q4_K + exact payload + even od + the gates on
    assert!(dsc(TensorType::Q4_K, 2, bytes, od, id, true));
    // each gate refused on its own
    assert!(
        !dsc(TensorType::Q4_K, 2, bytes, od, id, false),
        "r59 gates off"
    );
    assert!(
        !dsc(TensorType::Q4_K, 2, bytes, od + 1, id, true),
        "an odd od has no row pair to stage"
    );
    // the type gate: q4_0 has q4_K's exact bytes-per-element ratio, so only the type
    // gate can refuse a same-length q4_0 payload
    assert_eq!(
        od * (id / 32) * 18,
        bytes,
        "q4_0 length == q4_K length here"
    );
    assert!(
        !dsc(TensorType::Q4_0, 2, bytes, od, id, true),
        "the type gate is the only thing that can refuse q4_0"
    );
    // the payload gate: a q8_0-length payload is refused even at the right type
    let q80 = od * (id / 32) * 34;
    assert!(q80 > bytes);
    assert!(!dsc(TensorType::Q4_K, 2, q80, od, id, true));
    // F16 must never reach the plane even if its length happened to match
    assert!(!dsc(TensorType::F16, 2, bytes, od, id, true));
}

/// The quantized arm keeps the pre-#167 dispatch exactly: q6_K is the padded repack,
/// q8_0 adds its optional planes for a MatMul consumer, every other quant is raw and
/// clears the flag, and q4_K is the one type that does **not** clear it.
#[test]
fn the_quantized_arm_matches_the_pre_167_dispatch() {
    let (id, od) = (1024usize, 3072usize);
    assert_eq!(
        cuda_weight_reg(TensorType::Q6_K, 2, 0, od, id, true, true),
        CudaWeightReg::Q6kPadded
    );
    for t in [
        TensorType::Q4_0,
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
        TensorType::Q5_K,
        TensorType::Q8_0,
    ] {
        let got = cuda_weight_reg(t, 2, 0, od, id, false, true);
        let want = CudaWeightReg::Raw {
            q80_planes: t == TensorType::Q8_0,
            clear_nb_bt_only: true,
            q4k_dsc: false,
        };
        assert_eq!(got, want, "{t:?}");
    }
    assert_eq!(
        cuda_weight_reg(TensorType::Q4_K, 2, 0, od, id, false, true),
        CudaWeightReg::Raw {
            q80_planes: false,
            clear_nb_bt_only: false,
            q4k_dsc: false,
        },
        "q4_K is NB-BT-consumable: it must not clear the flag"
    );
}

/// #167 audit: the 1-D f32 norms/biases are registered but must **not** clear the
/// NB-BT-only flag (they are not matmul weights), while a 2-D f32 weight must. The
/// pre-extraction `shape.len() == 2` was always false on a `[i64; 4]`; this pins the
/// corrected rank rule at both ranks so a regression to "never" or "always" fails.
#[test]
fn only_a_2d_f32_weight_clears_the_nb_bt_flag() {
    let clear = |rank| match cuda_weight_reg(TensorType::F32, rank, 0, 1024, 1024, true, true) {
        CudaWeightReg::Raw {
            clear_nb_bt_only, ..
        } => clear_nb_bt_only,
        other => panic!("expected Raw, got {other:?}"),
    };
    assert!(!clear(1), "a 1-D norm/bias is not a matmul weight");
    assert!(clear(2), "a 2-D f32 weight is a matmul weight");
}

/// The pure rule answers by type, not by accident: the three engine-relevant answers
/// for one geometry are three different variants.
#[test]
fn the_rule_distinguishes_the_three_registration_kinds() {
    let (id, od) = (1024usize, 3072usize);
    assert_eq!(
        cuda_weight_reg(TensorType::Q6_K, 2, 0, od, id, true, true),
        CudaWeightReg::Q6kPadded
    );
    assert!(matches!(
        cuda_weight_reg(TensorType::Q8_0, 2, 0, od, id, true, true),
        CudaWeightReg::Raw { .. }
    ));
    assert_eq!(
        cuda_weight_reg(TensorType::I8, 2, 0, od, id, true, true),
        CudaWeightReg::None
    );
}

/// #1031: the Q5_K `W_dsc` plane is admitted only for a Q5_K **MatMul**
/// consumer with the exact 176-byte-block payload, on a device whose raw-NB
/// kernel is live and with the opt-in gates on. Each refusal is exercised on
/// its own, and the Q5_0 same-length case pins the type gate that a length test
/// alone cannot provide (both types are 176 B per 256 values). The consumer
/// mapping pins the 7B embedding-only skip and the tied-lm_head exception.
#[test]
fn q5k_dsc_plane_requires_a_matmul_consumer_exact_payload_and_mmq_gates() {
    let (id, od) = (1024usize, 1024usize);
    let payload = od * (id / 256) * 176;
    assert!(
        q5k_dsc_plane_admitted(TensorType::Q5_K, payload, od, id, true, true),
        "a MatMul Q5_K with the exact payload on an MMQ device is admitted"
    );
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_K, payload, od, id, true, false),
        "a non-MatMul Q5_K (e.g. untied token_embd) must not get a plane"
    );
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_K, payload, od, id, false, true),
        "the opt-in/config + MMQ-device gates must all hold"
    );
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_K, payload, od + 1, id, true, true),
        "an odd od has no row pair to stage"
    );
    let payload_896 = od * (896 / 256) * 176;
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_K, payload_896, od, 896, true, true),
        "id must be a whole 256-k multiple"
    );
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_K, payload - 1, od, id, true, true),
        "the payload must be exactly od * (id / 256) * 176"
    );
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_K, payload + 1, od, id, true, true),
        "a longer payload is refused too (equality, not a lower bound)"
    );
    let q5_0 = od * (id / 32) * 22;
    assert_eq!(q5_0, payload, "Q5_0 length == Q5_K length here");
    assert!(
        !q5k_dsc_plane_admitted(TensorType::Q5_0, q5_0, od, id, true, true),
        "the type gate is the only check that refuses a same-length Q5_0"
    );
    // Consumer mapping: untied token_embd is embedding-only; tied embeddings
    // (no separate output.weight) are also lm_head MatMul input and keep it;
    // output.weight and every block weight are MatMul consumers.
    assert!(!q5k_matmul_consumer("token_embd.weight", true));
    assert!(q5k_matmul_consumer("token_embd.weight", false));
    assert!(q5k_matmul_consumer("output.weight", true));
    assert!(q5k_matmul_consumer("blk.0.ffn_gate.weight", true));
}

/// #1116: the Q8_0 optional planes are MatMul-only, so the shared consumer role
/// gates all three of them. A separate `output.weight` makes `token_embd.weight`
/// embedding-only and it gets none (the 7B geometry); tied embeddings keep the
/// planes because the same tensor is the lm_head input; `output.weight` and every
/// block weight keep them; non-Q8_0 types never take the Q8_0 planes.
#[test]
fn q80_planes_require_a_matmul_consumer() {
    // 7B token_embd geometry: [in=3584, out=152064].
    let (id, od) = (3584usize, 152064usize);
    let q80 =
        |ttype, matmul_consumer| match cuda_weight_reg(ttype, 2, 0, od, id, false, matmul_consumer)
        {
            CudaWeightReg::Raw { q80_planes, .. } => q80_planes,
            other => panic!("expected Raw, got {other:?}"),
        };
    assert!(
        q80(TensorType::Q8_0, true),
        "a MatMul Q8_0 weight keeps its p32/pad48/kmajor planes"
    );
    assert!(
        !q80(TensorType::Q8_0, false),
        "an embedding-only token_embd must not build Q8_0 planes"
    );
    // The consumer mapping is the same one #1031 uses for the Q5_K W_dsc plane:
    // untied token_embd is embedding-only; tied token_embd is also the lm_head
    // MatMul input; output.weight and every block weight are MatMul consumers.
    assert!(!q5k_matmul_consumer("token_embd.weight", true));
    assert!(q5k_matmul_consumer("token_embd.weight", false));
    assert!(q5k_matmul_consumer("output.weight", true));
    assert!(q5k_matmul_consumer("blk.0.ffn_down.weight", true));
    // Positive control: the Q8_0 plane decision is type-gated, so a K-quant or
    // padded Q6_K weight never reports q80 planes even with a MatMul consumer.
    // The F32/F16/BF16 arms are the same: the old call site's byte-length guard
    // let F32 1-D norms (shape [N, 1]) through as bogus q80_pad48 planes; the
    // q80_planes flag is Q8_0-only now (#1116).
    assert!(!q80(TensorType::Q4_K, true));
    assert!(!q80(TensorType::F32, true));
    assert!(!q80(TensorType::F16, true));
    assert!(!q80(TensorType::BF16, true));
    assert!(matches!(
        cuda_weight_reg(TensorType::Q6_K, 2, 0, od, id, false, true),
        CudaWeightReg::Q6kPadded
    ));
}

/// #1117: the Q8_0 prefill planes (`q80_pad48`, or `q80_kmajor` when pad48 is
/// off) are device-gated on the MMQ prefill path. Turing/sm_75 (tier
/// `mmq = false`) and `MINFER_MMQ=0` run the f16 prefill GEMM, so the planes
/// would be dead weight in the same per-load cap the decode `q80_p32` planes
/// need; `q80_p32` keeps its #1116 type/consumer rule on every tier (its MMVQ
/// arm still runs there).
#[test]
fn q80_prefill_planes_require_an_mmq_prefill_device() {
    // The pure admission: family admitted (Q8_0 MatMul, #1116) × device MMQ.
    assert!(q80_prefill_planes_admitted(true, true));
    assert!(
        !q80_prefill_planes_admitted(true, false),
        "Turing/sm_75 or MINFER_MMQ=0 must drop both prefill planes"
    );
    assert!(
        !q80_prefill_planes_admitted(false, true),
        "an embedding-only token_embd / non-Q8_0 weight never gets them (#1116)"
    );
    assert!(!q80_prefill_planes_admitted(false, false));

    // The family decision the helper consumes is the same #1116 value that gates
    // the decode p32 plane: an admitted Q8_0 MatMul weight is split by the device
    // flag, while a refused weight stays refused on an MMQ device.
    let (id, od) = (3584usize, 152064usize);
    let q80_planes = |ttype, consumer| match cuda_weight_reg(ttype, 2, 0, od, id, false, consumer) {
        CudaWeightReg::Raw { q80_planes, .. } => q80_planes,
        other => panic!("expected Raw, got {other:?}"),
    };
    let admitted = q80_planes(TensorType::Q8_0, true);
    assert!(admitted);
    assert!(q80_prefill_planes_admitted(admitted, true));
    assert!(
        !q80_prefill_planes_admitted(admitted, false),
        "the decode p32 plane still registers (the family is admitted); only the prefill pair is dropped"
    );
    assert!(!q80_prefill_planes_admitted(
        q80_planes(TensorType::Q8_0, false),
        true
    ));
    assert!(!q80_prefill_planes_admitted(
        q80_planes(TensorType::Q4_K, true),
        true
    ));
}

/// #1151: the q4_K decode dense split-plane is skipped for a Q4_K tensor whose
/// `nt == 1` decode matmul is served by a fused concat — the concat weight gets
/// the plane through `register_cuda_concat_weight`, so the separate tensor's
/// plane would be one no decode matmul reads. The rule mirrors the loaders'
/// concat creation exactly: `fuse_qkv` / `fuse_ffn`, the layer on the device,
/// matching type + input dim, and the FFN `gate.ne[1] <= 16384` gate.
#[test]
fn q4k_dpl_skips_tensors_shadowed_by_a_fused_concat() {
    use crate::gguf::GgmlType;
    fn ti(name: &str, ty: GgmlType, ne0: i64, ne1: i64) -> crate::gguf::GgufTensorInfo {
        crate::gguf::GgufTensorInfo {
            name: name.to_string(),
            ne: [ne0, ne1, 1, 1],
            nb: [0; 4],
            type_: ty,
            offset: 0,
        }
    }
    let owned = vec![
        // Layer 0: all-Q4_K q/k/v and Q4_K gate/up with nf 3072 -> both fusions.
        ti("blk.0.attn_q.weight", GgmlType::Q4_K, 1024, 2048),
        ti("blk.0.attn_k.weight", GgmlType::Q4_K, 1024, 1024),
        ti("blk.0.attn_v.weight", GgmlType::Q4_K, 1024, 1024),
        ti("blk.0.ffn_gate.weight", GgmlType::Q4_K, 1024, 3072),
        ti("blk.0.ffn_up.weight", GgmlType::Q4_K, 1024, 3072),
        // Layer 1: Q6_K v (no QKV concat) and nf 18944 (above the FFN fusion gate).
        ti("blk.1.attn_q.weight", GgmlType::Q4_K, 1024, 2048),
        ti("blk.1.attn_k.weight", GgmlType::Q4_K, 1024, 1024),
        ti("blk.1.attn_v.weight", GgmlType::Q6_K, 1024, 1024),
        ti("blk.1.ffn_gate.weight", GgmlType::Q4_K, 3584, 18944),
        ti("blk.1.ffn_up.weight", GgmlType::Q4_K, 3584, 18944),
        // Layer 2: all Q4_K but off the device under the 2-layer plan.
        ti("blk.2.attn_q.weight", GgmlType::Q4_K, 1024, 2048),
        ti("blk.2.attn_k.weight", GgmlType::Q4_K, 1024, 1024),
        ti("blk.2.attn_v.weight", GgmlType::Q4_K, 1024, 1024),
    ];
    let map: std::collections::HashMap<String, (usize, &crate::gguf::GgufTensorInfo)> = owned
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), (i, t)))
        .collect();
    let plan = |gpu_layers| crate::graph::offload::OffloadPlan {
        gpu_layers,
        n_layers: 3,
    };
    let sorted = |set: std::collections::HashSet<String>| {
        let mut v: Vec<String> = set.into_iter().collect();
        v.sort();
        v
    };
    // Default: both fusions on, layers 0-1 on device. Layer 0's q/k/v and gate/up
    // are shadowed; layer 1 keeps its planes (no qkv concat, nf 18944); layer 2
    // is off the device so no concat exists.
    assert_eq!(
        sorted(q4k_dpl_shadowed_names(&map, 3, plan(2), true, true)),
        vec![
            "blk.0.attn_k.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "blk.0.attn_v.weight".to_string(),
            "blk.0.ffn_gate.weight".to_string(),
            "blk.0.ffn_up.weight".to_string(),
        ]
    );
    // MINFER_NO_FUSE_QKV=1 / MINFER_NO_FUSE_FFN=1: no concat, nothing is shadowed.
    assert!(q4k_dpl_shadowed_names(&map, 3, plan(2), false, false).is_empty());
    // Only the QKV fusion: layer 0 q/k/v shadowed, gate/up keep their planes.
    assert_eq!(
        sorted(q4k_dpl_shadowed_names(&map, 3, plan(2), true, false)),
        vec![
            "blk.0.attn_k.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "blk.0.attn_v.weight".to_string(),
        ]
    );
    // Only the FFN fusion: layer 0 gate/up shadowed, layer 1's stay (nf > 16384).
    assert_eq!(
        sorted(q4k_dpl_shadowed_names(&map, 3, plan(2), false, true)),
        vec![
            "blk.0.ffn_gate.weight".to_string(),
            "blk.0.ffn_up.weight".to_string(),
        ]
    );
    // All three layers on device: layer 2's all-Q4_K q/k/v become shadowed too.
    assert_eq!(
        sorted(q4k_dpl_shadowed_names(&map, 3, plan(3), true, false)).len(),
        6
    );
}

/// #1225: the same shadow rule for the Q8_0 decode p32 plane. The wrapper
/// carries the p32 registration floor (`id >= 2048`, `id % 32 == 0`), so a
/// Qwen3-0.6B-width source (`id = 1024`) never enters the set, and the FFN
/// `nf <= 16384` and mixed-type gates keep layers without a concat out.
#[test]
fn q80_p32_skips_tensors_shadowed_by_a_fused_concat() {
    use crate::gguf::GgmlType;
    fn ti(name: &str, ty: GgmlType, ne0: i64, ne1: i64) -> crate::gguf::GgufTensorInfo {
        crate::gguf::GgufTensorInfo {
            name: name.to_string(),
            ne: [ne0, ne1, 1, 1],
            nb: [0; 4],
            type_: ty,
            offset: 0,
        }
    }
    let owned = vec![
        // Layer 0 (Qwen3-8B Q8_0): both fusions, all five sources get no p32.
        ti("blk.0.attn_q.weight", GgmlType::Q8_0, 4096, 4096),
        ti("blk.0.attn_k.weight", GgmlType::Q8_0, 4096, 1024),
        ti("blk.0.attn_v.weight", GgmlType::Q8_0, 4096, 1024),
        ti("blk.0.ffn_gate.weight", GgmlType::Q8_0, 4096, 12288),
        ti("blk.0.ffn_up.weight", GgmlType::Q8_0, 4096, 12288),
        // Layer 1: Qwen3-0.6B width, below the p32 id floor — a concat exists
        // but no p32 plane does, so nothing is collected.
        ti("blk.1.attn_q.weight", GgmlType::Q8_0, 1024, 2048),
        ti("blk.1.attn_k.weight", GgmlType::Q8_0, 1024, 1024),
        ti("blk.1.attn_v.weight", GgmlType::Q8_0, 1024, 1024),
        ti("blk.1.ffn_gate.weight", GgmlType::Q8_0, 1024, 3072),
        ti("blk.1.ffn_up.weight", GgmlType::Q8_0, 1024, 3072),
        // Layer 2: mixed QKV (no concat) and nf 18944 (above the FFN gate).
        ti("blk.2.attn_q.weight", GgmlType::Q8_0, 4096, 4096),
        ti("blk.2.attn_k.weight", GgmlType::Q8_0, 4096, 1024),
        ti("blk.2.attn_v.weight", GgmlType::Q6_K, 4096, 1024),
        ti("blk.2.ffn_gate.weight", GgmlType::Q8_0, 4096, 18944),
        ti("blk.2.ffn_up.weight", GgmlType::Q8_0, 4096, 18944),
        // Layer 3: all-Q8_0 (Qwen3-8B) but off the device under the 3-layer plan.
        ti("blk.3.attn_q.weight", GgmlType::Q8_0, 4096, 4096),
        ti("blk.3.attn_k.weight", GgmlType::Q8_0, 4096, 1024),
        ti("blk.3.attn_v.weight", GgmlType::Q8_0, 4096, 1024),
        ti("blk.3.ffn_gate.weight", GgmlType::Q8_0, 4096, 12288),
        ti("blk.3.ffn_up.weight", GgmlType::Q8_0, 4096, 12288),
    ];
    let map: std::collections::HashMap<String, (usize, &crate::gguf::GgufTensorInfo)> = owned
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), (i, t)))
        .collect();
    let plan = |gpu_layers| crate::graph::offload::OffloadPlan {
        gpu_layers,
        n_layers: 4,
    };
    let sorted = |set: std::collections::HashSet<String>| {
        let mut v: Vec<String> = set.into_iter().collect();
        v.sort();
        v
    };
    // Both fusions on, layers 0-2 on device: only layer 0 is shadowed.
    assert_eq!(
        sorted(q80_p32_shadowed_names(&map, 4, plan(3), true, true)),
        vec![
            "blk.0.attn_k.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "blk.0.attn_v.weight".to_string(),
            "blk.0.ffn_gate.weight".to_string(),
            "blk.0.ffn_up.weight".to_string(),
        ]
    );
    // MINFER_NO_FUSE_QKV=1 / MINFER_NO_FUSE_FFN=1: no concat, nothing shadowed.
    assert!(q80_p32_shadowed_names(&map, 4, plan(3), false, false).is_empty());
    assert_eq!(
        sorted(q80_p32_shadowed_names(&map, 4, plan(3), true, false)),
        vec![
            "blk.0.attn_k.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "blk.0.attn_v.weight".to_string(),
        ]
    );
    assert_eq!(
        sorted(q80_p32_shadowed_names(&map, 4, plan(3), false, true)),
        vec![
            "blk.0.ffn_gate.weight".to_string(),
            "blk.0.ffn_up.weight".to_string(),
        ]
    );
    // All four layers on device: layer 3 joins; layer 2 still has no concat.
    let all = q80_p32_shadowed_names(&map, 4, plan(4), true, false);
    assert_eq!(all.len(), 6);
    assert!(all.contains("blk.3.attn_q.weight"));
    assert!(!all.contains("blk.2.attn_q.weight"));
}
