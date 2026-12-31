//! The one CUDA per-tensor weight-registration rule shared by the qwen2 and qwen3
//! loaders (issue #167).
//!
//! Before #167 each loader carried its own copy of this dispatch, and the two copies had
//! already drifted twice: the qwen3 copy had neither the q4_K `W_dsc` plane registration
//! (r59, the rule #165 hardened into [`crate::q4k_dsc::q4k_dsc_plane_admitted`]) nor the
//! `TensorType::F16` branch (#141). A q4_K Qwen3 weight therefore fell back to
//! `mmq_raw_nb_bt`'s in-kernel scalar dsc decode, and an f16 Qwen3 model was dropped to
//! the CPU by the all-or-nothing `weights_on_cuda` gate even on a build with the f16
//! kernels. Both loaders now call [`register_cuda_weight`], so the type coverage has one
//! authority and cannot diverge by edit.
//!
//! The **decision** ([`cuda_weight_reg`]) is pure on purpose — no `CudaState`, no
//! environment. CI's CUDA job only compile-checks the device modules (a hosted runner has
//! no GPU), so a predicate that lived behind `#[cfg(feature = "cuda")]` would never be
//! *run* in CI; keeping it pure means the CPU job executes its tests. [`register_cuda_weight`]
//! is the thin `cuda`-gated half that carries the decision out.
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use crate::tensor::TensorType;

/// What the CUDA loader does with one weight tensor — the result of [`cuda_weight_reg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CudaWeightReg {
    /// No CUDA kernel dispatches this weight's type: leave the registry untouched. The
    /// loader still counts the tensor's bytes for the offload report (pre-#167 behaviour,
    /// kept), and the model-level `weights_on_cuda` type gate then refuses it, so the plan
    /// drops to CPU with the loader's loud line.
    None,
    /// Register the bytes as they are (`CudaState::register_weight`), plus any extras
    /// below. The plain raw registration is what every non-padded kernel reads.
    Raw {
        /// q8_0: also register the optional MatMul-only planes — the decode p32
        /// split pair and the prefill pad48/kmajor plane — when a MatMul consumes
        /// this tensor (#1116). An embedding-only `token_embd.weight` gets none;
        /// tied embeddings keep them because the same tensor is the lm_head input.
        q80_planes: bool,
        /// This weight is not NB-BT-consumable, so the r60 mode-2 skip-write producer
        /// upstream is unsound for it: clear the process-wide flag (see
        /// `CudaState::clear_mmq_nb_bt_only`). Any such weight in any loaded model
        /// degrades the mix to mode 1.
        clear_nb_bt_only: bool,
        /// q4_K: also register the r59 `W_dsc` f32-pair plane, under
        /// [`crate::q4k_dsc::q4k_dsc_plane_admitted`] and the r59 dispatch gates.
        q4k_dsc: bool,
    },
    /// q6_K: register the padded 224-byte repack so the matmul kernel can use aligned
    /// uint4 weight loads (7e②).
    Q6kPadded,
}

/// #1031/#1116: is this tensor a **MatMul consumer** for the optional
/// MatMul-only planes?
///
/// Only a MatMul reads these planes: the Q5_K `W_dsc` plane (#1031) and the
/// Q8_0 p32/pad48/kmajor planes (#1116) are looked up by the weight's device
/// pointer inside the MatMul kernels. A separate `output.weight` means
/// `token_embd.weight` serves only the embedding lookup; with tied embeddings
/// (no `output.weight`) the same tensor is also the lm_head MatMul input, so its
/// planes are consumed and kept. Every other tensor is assumed to be a MatMul
/// weight; the type gates still keep norms, biases and non-matching types out.
///
/// The `q5k_` name predates #1116 (the predicate was introduced for the Q5_K
/// `W_dsc` gate) and is kept so record 184 and ADR-0085 stay exact.
pub(crate) fn q5k_matmul_consumer(tensor_name: &str, has_separate_output: bool) -> bool {
    if tensor_name == "token_embd.weight" {
        !has_separate_output
    } else {
        true
    }
}

/// #1031: the consumer-aware Q5_K `W_dsc` admission rule.
///
/// The plane is useful only for a Q5_K MatMul weight on an MMQ-capable device.
/// The type gate is load-bearing: Q5_0 has the same bytes-per-element ratio as
/// Q5_K (22 B / 32 values == 176 B / 256 values), so only the type check can
/// refuse a same-length Q5_0 payload. The payload check is exact equality, the
/// same rule as the q4_K plane (ADR-0035), and `id % 256 == 0` / `od % 2 == 0`
/// are the raw kernel's whole-block and row-pair staging requirements.
///
/// `gates_on` carries the config gates (`MINFER_MMQ_Q5K_DSC` and its raw-NB
/// companions) and the resolved device's MMQ availability, so a Turing card
/// never builds a plane its raw-NB kernel cannot read. The decision is pure so
/// the CPU CI job exercises it without a GPU.
pub(crate) fn q5k_dsc_plane_admitted(
    ttype: TensorType,
    payload_bytes: usize,
    od: usize,
    id: usize,
    gates_on: bool,
    matmul_consumer: bool,
) -> bool {
    ttype == TensorType::Q5_K
        && gates_on
        && matmul_consumer
        && od > 0
        && id > 0
        && id % 256 == 0
        && od % 2 == 0
        && payload_bytes == od.saturating_mul(id / 256).saturating_mul(176)
}

/// The shared CUDA weight-registration decision.
///
/// * `ttype` — the tensor's GGUF type.
/// * `rank` — its number of stored dimensions (`ggml_n_dims`): trailing 1s dropped, at
///   least 1. Only the F32 arm reads it (a 2-D f32 tensor is a matmul weight; a 1-D one is
///   a norm/bias).
/// * `payload_bytes` — the sliced payload length, for the q4_K dsc payload contract.
/// * `od`, `id` — the GGUF geometry: `ne[1]` (output rows) and `ne[0]` (input width).
/// * `dsc_gates_on` — the r59 dispatch gates (`MINFER_MMQ_RAW_NB` + `MINFER_MMQ_A_TRANSPOSE`
///   + `MINFER_MMQ_Q4K_DSC != "0"`). Passed in, not read here, so this stays environment-free.
/// * `matmul_consumer` — whether any MatMul reads this weight; `false` for an
///   embedding-only `token_embd.weight` when a separate `output.weight` exists
///   (`q5k_matmul_consumer`). Every Q8_0 optional plane is MatMul-only, so this
///   gates them (#1116).
///
/// The quantized set mirrors the loader `matches!` it replaces; F16 and F32 are separate
/// arms because neither is a block-quant payload and neither may reach the dsc plane.
pub(crate) fn cuda_weight_reg(
    ttype: TensorType,
    rank: usize,
    payload_bytes: usize,
    od: usize,
    id: usize,
    dsc_gates_on: bool,
    matmul_consumer: bool,
) -> CudaWeightReg {
    let quantized = matches!(
        ttype,
        TensorType::Q4_0
            | TensorType::Q4_1
            | TensorType::Q4_K
            | TensorType::Q5_0
            | TensorType::Q5_1
            | TensorType::Q5_K
            | TensorType::Q6_K
            | TensorType::Q8_0
    );
    if quantized {
        if ttype == TensorType::Q6_K {
            return CudaWeightReg::Q6kPadded;
        }
        return CudaWeightReg::Raw {
            q80_planes: ttype == TensorType::Q8_0 && matmul_consumer,
            clear_nb_bt_only: !matches!(ttype, TensorType::Q4_K | TensorType::Q6_K),
            // `od % 2 == 0` is the r59 row-pair cp.async staging requirement, not a
            // payload property, which is why it is here and not in the payload contract.
            // `q4k_dsc_plane_admitted` carries the type and the exact-length payload gate.
            q4k_dsc: dsc_gates_on
                && od % 2 == 0
                && crate::q4k_dsc::q4k_dsc_plane_admitted(ttype, payload_bytes, od, id),
        };
    }
    if ttype == TensorType::F16 {
        // #141: f16 weights register raw (2 B/element) and the device matmul kernel
        // converts in-register — no f32 copy, so the memory the f16 file exists to save
        // is actually saved. Deliberately not in the quantized set above: that arm's dsc
        // plane gate would build a plane out of f16 bytes no kernel can read.
        return CudaWeightReg::Raw {
            q80_planes: false,
            // r60: f16 is not NB-BT-consumable — its GEMM reads the f32 activations, so
            // a mode-2 skip-write producer upstream would feed it a dead buffer.
            clear_nb_bt_only: true,
            q4k_dsc: false,
        };
    }
    if ttype == TensorType::F32 {
        return CudaWeightReg::Raw {
            q80_planes: false,
            // r60: a 2-D F32 weight is a matmul weight (norms/biases are 1-D) — its GEMM
            // reads the f32 A directly, so a mode-2 skip-write producer upstream would
            // feed it a dead buffer.
            //
            // #167 audit: the pre-extraction code spelled this `tensor.shape.len() == 2`,
            // but `Tensor::shape` is a `[i64; 4]`, so the test was *always false* in both
            // loaders and the flag was never cleared for a 2-D f32 weight. The intent is
            // restored here by taking the real rank. It can only disable the mode-2 MMQ
            // optimization (never change a result), and no model in the gate set has a
            // 2-D f32 matmul weight — but the dead test is not carried forward.
            clear_nb_bt_only: rank == 2,
            q4k_dsc: false,
        };
    }
    if ttype == TensorType::BF16 {
        // #208 (the CUDA half): bf16 registers raw, exactly like f16 above — the
        // 2 B/element words stay on the device and `bf16_f32_matmul_vec` /
        // `_scalar` / `embed_rows_bf16` promote in-register with the exact
        // `f32::from_bits(bits << 16)` decode. No f32 copy at registration, so the
        // memory a bf16 file exists to save is actually saved. Like f16 it is
        // deliberately outside the quantized `matches!` above (that arm's dsc-plane
        // gate has no type check and would expand bf16 bytes into a plane no kernel
        // reads) and it clears the NB-BT-only flag (its GEMM reads the f32
        // activations, so a mode-2 skip-write producer upstream would feed it a dead
        // buffer).
        //
        // **The Metal registration arm is not here** — it lives inline in each
        // loader and has read `matches!(ttype, F32 | F16 | BF16)` since #208's Metal
        // half (PR #323), so a bf16 GGUF runs on Metal too; this module is the CUDA
        // side's shared rule.
        return CudaWeightReg::Raw {
            q80_planes: false,
            clear_nb_bt_only: true,
            q4k_dsc: false,
        };
    }
    CudaWeightReg::None
}

/// #1117: the Q8_0 **prefill** planes (`q80_pad48`, or `q80_kmajor` when pad48 is
/// off) are read only by the MMQ prefill path. The decode `q80_p32` plane is read
/// by the Q8_0 decode MMVQ arm on every tier (Turing included) and under
/// `MINFER_MMQ=0`, so it keeps its #1116 type/consumer rule alone.
///
/// On a device whose tier resolves `mmq = false` (Turing/sm_75, tier key 750) or
/// under `MINFER_MMQ=0`, `cuda.mmq_active()` is false: prefill runs the f16 GEMM
/// (`prefill_gemm_f16`) and the two prefill planes are never read. Left ungated
/// they were dead weight inside the same per-load optional-plane cap the decode
/// p32 planes need — a Turing 7B Q8_0 load admitted +771.5 MiB of `q80_pad48`
/// (record/issue #1117 context: predicted first skip at `blk.12`), so the cap
/// went to planes no kernel could read instead of further `q80_p32` blocks.
///
/// `q80_planes` is the #1116 type/consumer decision (`Q8_0` MatMul weight);
/// `mmq_active` is `cuda.mmq_active()` (tier MMQ flag × `MINFER_MMQ`). The pure
/// decision keeps the rule CPU-testable, like `q4k_dsc_plane_admitted` and
/// `q5k_dsc_plane_admitted`.
pub(crate) fn q80_prefill_planes_admitted(q80_planes: bool, mmq_active: bool) -> bool {
    q80_planes && mmq_active
}

/// The shared concat-shadow rule: a source tensor whose `nt == 1` decode
/// matmul is served by a fused concat weight (`blk.{i}.attn_qkv` /
/// `blk.{i}.ffn_gu`) is shadowed, so its own decode plane would be a plane no
/// decode matmul ever reads. `eligible` is the plane's own admission predicate,
/// which keeps the returned set equal to the tensors that would otherwise get
/// that plane.
///
/// The conditions mirror the loaders' concat creation: `fuse_qkv` /
/// `fuse_ffn`, the layer on the device, all source tensors present with the
/// same type and input dim, and, for the FFN, `gate.ne[1] <= 16384` (the
/// build-side FFN fusion gate).
fn concat_shadowed_names(
    tensor_map: &std::collections::HashMap<String, (usize, &crate::gguf::GgufTensorInfo)>,
    n_layer: usize,
    plan: crate::graph::offload::OffloadPlan,
    fuse_qkv: bool,
    fuse_ffn: bool,
    eligible: impl Fn(&crate::gguf::GgufTensorInfo) -> bool,
) -> std::collections::HashSet<String> {
    let mut shadowed = std::collections::HashSet::new();
    // (id, od) of a tensor that would have the plane, else None.
    let plane = |name: &str| -> Option<(usize, usize)> {
        let info = &tensor_map.get(name)?.1;
        eligible(info).then_some((info.ne[0] as usize, info.ne[1] as usize))
    };
    for i in 0..n_layer {
        if !plan.on_device(i) {
            continue;
        }
        if fuse_qkv {
            let (q, k, v) = (
                plane(&format!("blk.{i}.attn_q.weight")),
                plane(&format!("blk.{i}.attn_k.weight")),
                plane(&format!("blk.{i}.attn_v.weight")),
            );
            if let (Some((id, _)), Some((k_id, _)), Some((v_id, _))) = (q, k, v) {
                if id == k_id && id == v_id {
                    for part in ["attn_q", "attn_k", "attn_v"] {
                        shadowed.insert(format!("blk.{i}.{part}.weight"));
                    }
                }
            }
        }
        if fuse_ffn {
            let (g, u) = (
                plane(&format!("blk.{i}.ffn_gate.weight")),
                plane(&format!("blk.{i}.ffn_up.weight")),
            );
            if let (Some((g_id, g_od)), Some((u_id, _))) = (g, u) {
                if g_id == u_id && g_od <= 16384 {
                    for part in ["ffn_gate", "ffn_up"] {
                        shadowed.insert(format!("blk.{i}.{part}.weight"));
                    }
                }
            }
        }
    }
    shadowed
}

/// #1151: the Q4_K weights whose `nt == 1` decode matmul is served by a fused
/// concat weight (`blk.{i}.attn_qkv` / `blk.{i}.ffn_gu`) instead of the tensor
/// itself. The separate tensor still registers its raw weight and its prefill
/// planes (`q4k_dsc`, padded q6_K), but a q4_K decode dense split-plane for it
/// would be a plane no decode matmul ever reads — the concat owns that decode
/// matmul and gets its own plane through [`register_cuda_concat_weight`].
///
/// Only Q4_K sources with a 256-multiple input dim are collected because only
/// those would have a `q4k_dpl` plane at all; for them the loader's
/// `concat_rows` length check holds (an exact GGUF payload).
pub(crate) fn q4k_dpl_shadowed_names(
    tensor_map: &std::collections::HashMap<String, (usize, &crate::gguf::GgufTensorInfo)>,
    n_layer: usize,
    plan: crate::graph::offload::OffloadPlan,
    fuse_qkv: bool,
    fuse_ffn: bool,
) -> std::collections::HashSet<String> {
    concat_shadowed_names(tensor_map, n_layer, plan, fuse_qkv, fuse_ffn, |info| {
        TensorType::from_ggml_type(info.type_) == TensorType::Q4_K && info.ne[0] % 256 == 0
    })
}

/// #1225: the Q8_0 weights whose `nt == 1` decode matmul is served by a fused
/// concat weight. The source tensor's `q80_p32` plane would never be read: the
/// concat owns that decode matmul and now gets the p32 plane through
/// [`register_cuda_concat_weight`]. The predicate carries the p32 registration
/// floor (`id >= 2048`, `id % 32 == 0`).
pub(crate) fn q80_p32_shadowed_names(
    tensor_map: &std::collections::HashMap<String, (usize, &crate::gguf::GgufTensorInfo)>,
    n_layer: usize,
    plan: crate::graph::offload::OffloadPlan,
    fuse_qkv: bool,
    fuse_ffn: bool,
) -> std::collections::HashSet<String> {
    concat_shadowed_names(tensor_map, n_layer, plan, fuse_qkv, fuse_ffn, |info| {
        TensorType::from_ggml_type(info.type_) == TensorType::Q8_0
            && info.ne[0] >= 2048
            && info.ne[0] % 32 == 0
    })
}

/// #1151: register a **fused concat weight** (`blk.{i}.attn_qkv` / `blk.{i}.ffn_gu`) on CUDA.
///
/// The concat copies are built by the loaders outside [`register_cuda_weight`] (they are
/// not GGUF tensors), and both loaders carried the same Q6_K-padded / plain-raw branch.
/// This is that rule plus the Q4_K decode dense split-plane, in one place: the concat's
/// rows are the byte-level concatenation of the source tensors' rows, which is exactly the
/// raw layout the dense plane is built from, so a Q4_K concat (`attn_qkv`, `ffn_gu`) gets
/// the same `q4k_dpl` sibling as a standalone Q4_K MatMul weight. `od` is the summed row
/// count and `id` the shared input width (the caller derives both from the source shapes).
/// #1225: the same rule now gives Q8_0 concat weights their `q80_p32` decode plane.
#[cfg(feature = "cuda")]
pub(crate) fn register_cuda_concat_weight(
    cuda: &crate::cuda::CudaState,
    name: &str,
    ttype: TensorType,
    data: &[u8],
    od: usize,
    id: usize,
) {
    if ttype == TensorType::Q6_K {
        cuda.register_weight_q6k_padded(name, data, od, id);
    } else {
        cuda.register_weight(name, data);
        if ttype == TensorType::Q4_K {
            cuda.register_weight_q4k_dpl(name, data, od, id);
        }
        if ttype == TensorType::Q8_0 {
            cuda.register_weight_q80_p32(name, data, od, id);
        }
    }
}

/// Carry out [`cuda_weight_reg`] against the process-wide CUDA registry — the one function
/// both loaders call for every weight tensor whose block the E5 offload plan puts on the
/// device.
///
/// `shape` is the `[i64; 4]` GGUF shape the loader built; `rank` is its stored dimension
/// count. Registration order (raw, then extras, then the flag) has no cross-effect: the
/// extras read the raw entry by name and the flag is an atomic. `NoCuda` is not a case
/// here — the caller only calls with a live `CudaState`. `matmul_consumer` is whether any
/// MatMul reads the tensor (#1116); `decode_plane_consumer` is false when a fused concat
/// owns the `nt == 1` decode matmul (#1151/#1225), so no decode-only plane is built for
/// the shadowed source.
#[cfg(feature = "cuda")]
pub(crate) fn register_cuda_weight(
    cuda: &crate::cuda::CudaState,
    reg_name: &str,
    ttype: TensorType,
    data: &[u8],
    shape: &[i64; 4],
    rank: usize,
    matmul_consumer: bool,
    decode_plane_consumer: bool,
) {
    // #171: the weight registrar is a failure-injection chokepoint
    // (`MINFER_TEST_CALL_FAIL=register_weight`) and an observable site. A `()`
    // return leaves a panic as the only failure channel, so it uses the panic
    // form.
    crate::testfail::note_checked("register_weight");
    crate::testfail::guard_panic("register_weight");
    // Issue #188: registration no longer takes the #185 device-entry guard.
    // `CudaState::register_weight` queues the H2D copy on the *context* stream and
    // waits on that stream (never a blocking `cudaMemcpy` on the legacy default
    // stream), the activation scratches are per stream, and the capture mode is
    // thread-local, so a registration may run while another engine captures on its
    // own stream. `register_cuda_weight`'s panic channel above is unchanged.
    let (id, od) = (shape[0] as usize, shape[1] as usize);
    let cfg = crate::config::get();
    let dsc_gates_on = cfg.mmq_raw_nb && cfg.mmq_a_transpose && cfg.mmq_q4k_dsc;
    // #1031: the Q5_K W_dsc gates include the resolved device's MMQ availability:
    // a device that cannot run the raw-NB kernel (e.g. Turing/sm_75) must not
    // pay for a plane no kernel reads.
    let q5k_dsc_gates_on = cfg.mmq_q5k_nb
        && cfg.mmq_q5k_dsc
        && cfg.mmq_raw_nb
        && cfg.mmq_a_transpose
        && cuda.mmq_active();
    match cuda_weight_reg(
        ttype,
        rank,
        data.len(),
        od,
        id,
        dsc_gates_on,
        matmul_consumer,
    ) {
        CudaWeightReg::None => {}
        CudaWeightReg::Q6kPadded => {
            cuda.register_weight_q6k_padded(reg_name, data, od, id);
        }
        CudaWeightReg::Raw {
            q80_planes,
            clear_nb_bt_only,
            q4k_dsc,
        } => {
            cuda.register_weight(reg_name, data);
            // #1116: every Q8_0 optional plane is read only from a MatMul, so an
            // embedding-only token_embd registers none; tied embeddings and
            // output.weight keep them. The raw registration above is unchanged.
            if q80_planes && decode_plane_consumer {
                cuda.register_weight_q80_p32(reg_name, data, od, id);
            }
            // #1117: the two prefill planes are read only by the MMQ prefill path;
            // Turing/sm_75 (`tier_mmq = false`) and `MINFER_MMQ=0` run the f16 GEMM
            // instead, so build them only where `cuda.mmq_active()`. The decode p32
            // registration above is deliberately outside this gate — its MMVQ arm
            // still runs on those devices.
            if q80_prefill_planes_admitted(q80_planes, cuda.mmq_active()) {
                // record 126: the prefill GEMM's chunk-major plane (opt-in, so the
                // default memory footprint is unchanged). #955 P1: the padded plane
                // replaces it when enabled — registering both would double the holding
                // record 148 measured.
                if cfg.mmq_q80_pad48 {
                    cuda.register_weight_q80_pad48(reg_name, data, od, id);
                } else if cfg.mmq_q80_kmajor {
                    cuda.register_weight_q80_kmajor(reg_name, data, od, id);
                }
            }
            if q4k_dsc {
                cuda.register_weight_q4k_dsc(reg_name, data, od, id);
            }
            // #1151: the Q4_K decode dense split-plane. Its consumer is the
            // `nt == 1` MMVQ family, so an embedding-only `token_embd.weight`
            // registers none (the #1116 consumer-aware rule, like the Q8_0
            // planes); tied embeddings and `output.weight` keep it. The method
            // gates on `MINFER_Q4K_DPL`, `id % 256 == 0` and the plane budget.
            if ttype == TensorType::Q4_K && matmul_consumer && decode_plane_consumer {
                cuda.register_weight_q4k_dpl(reg_name, data, od, id);
            }
            // #1022 phase 1 + #1031: the same r59 W_dsc plane for raw Q5_K
            // MatMul weights, under the consumer-aware admission rule. A
            // separate output.weight makes token_embd embedding-only; tied
            // embeddings keep its plane for lm_head. The Q5_K raw-NB kernel
            // remains the plane's only consumer.
            if q5k_dsc_plane_admitted(ttype, data.len(), od, id, q5k_dsc_gates_on, matmul_consumer)
            {
                cuda.register_weight_q5k_dsc(reg_name, data, od, id);
            }
            // #1022 phase 2: a pure legacy model can also request the
            // mode-2 skip-write producer window when every consumer is on the
            // legacy raw-NB path; the strict consumer map decides per node, so
            // mixed or ineligible models fall back to mode 1. #1072 extends the
            // same rule to Q5_K raw-NB consumers (the Q5_K_M mix is Q5_K +
            // Q6_K, both NB-BT); Q5_K keeps the flag only when its raw-NB gate
            // and whole-256 geometry hold. Keep the old clear for every other
            // type/flag combination.
            let legacy_raw_nb = matches!(
                ttype,
                TensorType::Q4_0 | TensorType::Q4_1 | TensorType::Q5_0 | TensorType::Q5_1
            ) && crate::config::get().mmq_legacy_nb
                && crate::config::get().mmq_raw
                && crate::config::get().mmq_raw_nb
                && crate::config::get().mmq_a_transpose
                && crate::config::get().mmq_raw_kd == 8
                && id % 256 == 0;
            let q5k_raw_nb = ttype == TensorType::Q5_K
                && cfg.mmq_q5k_nb
                && cfg.mmq_raw
                && cfg.mmq_raw_nb
                && cfg.mmq_a_transpose
                && cfg.mmq_raw_kd == 8
                && id % 256 == 0
                && cuda.mmq_active();
            if clear_nb_bt_only && !legacy_raw_nb && !q5k_raw_nb {
                cuda.clear_mmq_nb_bt_only();
            }
        }
    }
}

/// #1038: the device bytes the loader will register **before** any optional
/// expansion plane, used to size the optional-plane budget on a constrained card.
///
/// Sums every on-device GGUF tensor at the size the loader actually registers it
/// (q6_K is padded to 224-byte blocks) and adds the fused concat copies the loader
/// registers for QKV / FFN. Optional planes (q6_K dpl/exp/dsc, q4_K/q5_K dsc, q8_0
/// p32/kmajor/pad48) are deliberately excluded: they are admitted against the
/// leftover capacity. The optional plane budget must reserve room for the raw
/// weights, otherwise planes admitted early in the loop make later raw
/// registrations fail — the A2000 Q8_0 failure in #1038.
///
/// `fuse_qkv` / `fuse_ffn` mirror the loader's `EngineConfig` gates so the count
/// matches what will be registered.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_registered_weight_bytes(
    model: &crate::gguf::GgufModel,
    ns: &str,
    plan: crate::graph::offload::OffloadPlan,
    fuse_qkv: bool,
    fuse_ffn: bool,
) -> usize {
    use crate::gguf::GgufTensorInfo;
    use std::collections::HashMap;

    fn registered_bytes(ti: &GgufTensorInfo) -> usize {
        if TensorType::from_ggml_type(ti.type_) == TensorType::Q6_K {
            let (id, od) = (ti.ne[0].max(0) as usize, ti.ne[1].max(0) as usize);
            let nbe = id.div_ceil(256);
            let raw = od * nbe * 210;
            if od > 0 && id > 0 && ti.nbytes() >= raw {
                return od * nbe * 224;
            }
        }
        ti.nbytes()
    }

    fn concat_bytes(ts: &[&GgufTensorInfo]) -> usize {
        if ts.len() < 2 {
            return 0;
        }
        let tt = TensorType::from_ggml_type(ts[0].type_);
        if ts
            .iter()
            .any(|t| t.type_ != ts[0].type_ || t.ne[0] != ts[0].ne[0])
        {
            return 0;
        }
        // Mirrors `cuda::quant_block_bytes` / `concat_rows`: unsized (f32/bf16)
        // and unsupported types do not get a concat copy.
        let supported = matches!(
            tt,
            TensorType::Q4_0
                | TensorType::Q4_1
                | TensorType::Q5_0
                | TensorType::Q5_1
                | TensorType::Q8_0
                | TensorType::Q4_K
                | TensorType::Q5_K
                | TensorType::Q6_K
        );
        let bq = ts[0].type_.blck_size() as usize;
        let bb = ts[0].type_.type_size();
        let ne0 = ts[0].ne[0] as usize;
        if !supported || bq == 0 || bb == 0 || ne0 == 0 || ne0 % bq != 0 {
            return 0;
        }
        let rows: usize = ts.iter().map(|t| t.ne[1] as usize).sum();
        if tt == TensorType::Q6_K {
            // `register_weight_q6k_padded` pads the concat to 224-byte slots too.
            return rows * ne0.div_ceil(256) * 224;
        }
        rows * (ne0 / bq) * bb
    }

    let mut by_name: HashMap<&str, &GgufTensorInfo> = HashMap::new();
    let mut total = 0usize;
    for part in &model.parts {
        for ti in &part.ctx.info {
            by_name.insert(ti.name.as_str(), ti);
            let reg_name = if ns.is_empty() {
                ti.name.clone()
            } else {
                format!("{ns}{}", ti.name)
            };
            if plan.allows_weight(&reg_name) {
                total = total.saturating_add(registered_bytes(ti));
            }
        }
    }
    for i in 0..plan.gpu_layers {
        if fuse_qkv {
            let q = format!("blk.{i}.attn_q.weight");
            let k = format!("blk.{i}.attn_k.weight");
            let v = format!("blk.{i}.attn_v.weight");
            if let (Some(a), Some(b), Some(c)) = (
                by_name.get(q.as_str()),
                by_name.get(k.as_str()),
                by_name.get(v.as_str()),
            ) {
                total = total.saturating_add(concat_bytes(&[*a, *b, *c]));
            }
        }
        if fuse_ffn {
            let g = format!("blk.{i}.ffn_gate.weight");
            let u = format!("blk.{i}.ffn_up.weight");
            if let (Some(a), Some(b)) = (by_name.get(g.as_str()), by_name.get(u.as_str())) {
                // Loader gate: the fused FFN concat is only built when nf <= 16384.
                if a.ne[1] <= 16384 {
                    total = total.saturating_add(concat_bytes(&[*a, *b]));
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests;
