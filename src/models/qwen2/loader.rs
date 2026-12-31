// Qwen2 GGUF tensor loader

use crate::gguf::GgufContext;
use crate::graph::offload;
use crate::tensor::{Tensor, TensorType};
use crate::vec_ops::RopeStyle;

use super::tensor_names as tn;

/// Qwen2 hyperparameters — read from GGUF metadata.
#[derive(Debug, Clone)]
pub struct HParams {
    pub n_embd: i64,
    pub n_head: i64,
    pub n_head_kv: i64,
    pub n_layer: i64,
    pub n_ff: i64,
    pub n_vocab: i64,
    pub max_seq_len: i64,
    pub f_norm_rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub eos_token_id: u32,
    pub im_end_token_id: Option<u32>,
    pub eot_token_id: Option<u32>,
    pub eom_token_id: Option<u32>,
    pub rope_style: RopeStyle,
    /// #724: the `llama3` per-pair frequency factors, `None` when the file
    /// declares no scaling (see `models::rope_scaling`).
    pub rope_freqs: Option<crate::vec_ops::RopeFreqs>,
    /// Actual KV embedding dimension (ne[1] of K weight).
    /// May differ from `n_head_kv * n_embd_head()` when the model uses
    /// separate KV head dimensions (e.g. Qwen2.5-0.5B: kv_dim=128 vs n_embd=896).
    pub n_kv_embd: i64,
}

impl HParams {
    pub fn n_embd_head(&self) -> i64 {
        self.n_embd / self.n_head
    }

    pub fn attention_scale(&self) -> f32 {
        1.0 / (self.n_embd_head() as f32).sqrt()
    }
}

/// Per-layer weights for Qwen2.
#[derive(Clone)]
pub struct LayerWeights {
    pub attn_norm: Option<Tensor>,
    pub wq: Option<Tensor>,
    pub bq: Option<Tensor>,
    pub wk: Option<Tensor>,
    pub bk: Option<Tensor>,
    pub wv: Option<Tensor>,
    pub bv: Option<Tensor>,
    pub wo: Option<Tensor>,
    pub ffn_norm: Option<Tensor>,
    pub ffn_gate: Option<Tensor>,
    pub ffn_up: Option<Tensor>,
    pub ffn_down: Option<Tensor>,
}

impl LayerWeights {
    pub fn new() -> Self {
        Self {
            attn_norm: None,
            wq: None,
            bq: None,
            wk: None,
            bk: None,
            wv: None,
            bv: None,
            wo: None,
            ffn_norm: None,
            ffn_gate: None,
            ffn_up: None,
            ffn_down: None,
        }
    }
}

// ============================================================
// HParams extraction from GGUF
// ============================================================

fn get_i64(ctx: &GgufContext, key: &str) -> Option<i64> {
    ctx.get_key_val_i64(key)
}
fn get_f32(ctx: &GgufContext, key: &str) -> Option<f32> {
    ctx.get_key_val_f32(key)
}
fn get_u32(ctx: &GgufContext, key: &str) -> Option<u32> {
    for kv in &ctx.kv {
        if kv.key == key {
            return match kv.type_ {
                crate::gguf::GgufType::Uint32 => Some(kv.get_val_u32(0)),
                crate::gguf::GgufType::Int32 => Some(kv.get_val_i32(0) as u32),
                crate::gguf::GgufType::Uint64 => Some(kv.get_val_u64(0) as u32),
                crate::gguf::GgufType::Int64 => Some(kv.get_val_i64(0) as u32),
                _ => None,
            };
        }
    }
    None
}

pub fn hparams_from_gguf(ctx: &GgufContext) -> Option<HParams> {
    let n_vocab = {
        let mut found = 0i64;
        for kv in &ctx.kv {
            if kv.key == "tokenizer.ggml.tokens" && kv.is_array {
                found = kv.get_ne() as i64;
                break;
            }
        }
        found
    };

    // Try qwen2 prefix first, fall back to llama/generic
    let n_embd = get_i64(ctx, "qwen2.embedding_length")
        .or_else(|| get_i64(ctx, "llama.embedding_length"))?;
    let n_head = get_i64(ctx, "qwen2.attention.head_count")
        .or_else(|| get_i64(ctx, "llama.attention.head_count"))?;
    let n_head_kv = get_i64(ctx, "qwen2.attention.head_count_kv")
        .or_else(|| get_i64(ctx, "llama.attention.head_count_kv"))
        .unwrap_or(n_head);
    let n_layer =
        get_i64(ctx, "qwen2.block_count").or_else(|| get_i64(ctx, "llama.block_count"))?;
    let n_ff = get_i64(ctx, "qwen2.feed_forward_length")
        .or_else(|| get_i64(ctx, "llama.feed_forward_length"))?;

    // #723: the rope layout is the **architecture's**, not the family's. llama.cpp's
    // `llama_model_rope_type` puts LLM_ARCH_LLAMA in the "normal RoPE, operating on
    // pairs of consecutive head values" branch (`llama-model.cpp:3513-3515`) and
    // Qwen2 in the NeoX branch, so the same loader has to ask the file which one
    // it is. Ignoring this rotates every position with the wrong pairing: the
    // values differ at every position, and a greedy run diverges immediately.
    let rope_style = rope_style_for(ctx.get_key_val_str("general.architecture").as_deref());

    let eos = get_u32(ctx, "tokenizer.ggml.eos_token_id").unwrap_or(0);
    let im_end = find_token_id(ctx, "<|im_end|>").or(Some(eos));
    // #723: Llama 3.x declares EOT/EOM as roles when the converter writes them,
    // and only as vocabulary entries when it does not — llama.cpp looks the id
    // up first and falls back to the token text (`llama-vocab.cpp:3012-3041`).
    let eot =
        get_u32(ctx, "tokenizer.ggml.eot_token_id").or_else(|| find_token_id(ctx, "<|eot_id|>"));
    let eom =
        get_u32(ctx, "tokenizer.ggml.eom_token_id").or_else(|| find_token_id(ctx, "<|eom_id|>"));

    Some(HParams {
        n_embd,
        n_head,
        n_head_kv,
        n_layer,
        n_ff,
        n_vocab,
        max_seq_len: get_i64(ctx, "qwen2.context_length")
            .or_else(|| get_i64(ctx, "llama.context_length"))
            .unwrap_or(32768),
        f_norm_rms_eps: get_f32(ctx, "qwen2.attention.layer_norm_rms_epsilon")
            .or_else(|| get_f32(ctx, "llama.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6),
        rope_freq_base: get_f32(ctx, "qwen2.rope.freq_base")
            .or_else(|| get_f32(ctx, "llama.rope.freq_base"))
            .unwrap_or(10000.0),
        rope_freq_scale: get_f32(ctx, "qwen2.rope.frequency_scale")
            .or_else(|| get_f32(ctx, "llama.rope.frequency_scale"))
            .unwrap_or(1.0),
        eos_token_id: eos,
        im_end_token_id: im_end,
        eot_token_id: eot,
        eom_token_id: eom,
        rope_style,
        // #724: resolved from the tensor index / metadata in `load`, which is the
        // only place that sees both. `None` until then, and for unscaled files.
        rope_freqs: None,
        n_kv_embd: n_head_kv * (n_embd / n_head), // default, updated from K weight shape below
    })
}

/// #723: the rope layout is the **architecture's**, not the family's. llama.cpp's
/// `llama_model_rope_type` puts `LLM_ARCH_LLAMA` in the "normal RoPE, operating on
/// pairs of consecutive head values" branch (`llama-model.cpp:3513-3515`) and the
/// Qwen families in the NeoX (half-split) branch. The same loader serves both, so
/// it asks the file which one it is; ignoring this rotates every position with the
/// wrong pairing and a greedy run diverges from the first token.
fn rope_style_for(arch: Option<&str>) -> RopeStyle {
    match arch {
        Some("llama") => RopeStyle::Interleaved,
        _ => RopeStyle::NonInterleaved,
    }
}

fn find_token_id(ctx: &GgufContext, target: &str) -> Option<u32> {
    for kv in &ctx.kv {
        if kv.key == "tokenizer.ggml.tokens" && kv.is_array {
            for i in 0..kv.get_ne() {
                if kv.get_val_str(i) == target {
                    return Some(i as u32);
                }
            }
        }
    }
    None
}

// ============================================================
// Tensor loading
// ============================================================

fn load_tensor(
    ctx: &GgufContext,
    // [#745] [#797] the part's backing: the tensor carries the handle, so its bytes
    // outlive the `GgufModel` it was read from. There is no `'static` slice.
    owner: &crate::gguf::PartBytes,
    ti: &crate::gguf::GgufTensorInfo,
    ns: &str,
    plan: crate::graph::offload::OffloadPlan,
    // #1031: whether the file has a separate `output.weight` (tied embeddings
    // make `token_embd.weight` a MatMul consumer too; see `weight_reg`).
    has_separate_output: bool,
    // #1151/#1225: whether an `nt == 1` decode matmul reads this tensor; false
    // for a weight shadowed by a fused concat (`q4k_dpl_shadowed_names`,
    // `q80_p32_shadowed_names`).
    decode_plane_consumer: bool,
    device_bytes: &std::cell::Cell<usize>,
) -> Tensor {
    let ttype = TensorType::from_ggml_type(ti.type_);
    let _ = (has_separate_output, decode_plane_consumer);
    // Registry names are namespaced for non-primary models (see the model's `ns` field):
    // the tensor's logical name (set_name) and every GPU registration use the
    // prefixed form, so a second model cannot collide with the first one's
    // name-keyed registry entries.
    let reg_name = if ns.is_empty() {
        ti.name.clone()
    } else {
        format!("{ns}{}", ti.name)
    };
    let mut shape = [1i64; 4];
    for j in 0..4 {
        shape[j] = ti.ne[j];
    }
    let off = ctx.offset + ti.offset as usize;
    // Use GGML type for byte-size calculation — always correct regardless of TensorType mapping
    // (E5 S2: `GgufTensorInfo::nbytes` is the same arithmetic, shared with the offload fit).
    let ts = ti.type_.type_size();
    let bs = ti.type_.blck_size() as usize;
    let nbytes = ti.nbytes();

    let mut strides = [0usize; 4];
    strides[0] = ts;
    strides[1] = strides[0] * (shape[0] / bs as i64) as usize;
    for j in 2..4 {
        strides[j] = strides[j - 1] * shape[j - 1] as usize;
    }

    // The tensor is a range of the part's bytes, not a borrowed `'static` slice:
    // `TensorData` owns the handle and validates the range once.
    let mut tensor = Tensor::from_part(ttype, &shape, &strides, owner.clone(), off, nbytes);
    tensor.set_name(&reg_name);

    // Register weight tensors with GPU backends — only when the E5 offload plan puts this
    // tensor's block on the device. That filter is the whole point of the plan: registering
    // a non-offloaded block would spend the device memory the plan exists to save. A tensor
    // outside any block (the embedding, the final norm, `lm_head`) follows the device only
    // under a full plan (`OffloadPlan::allows_weight`).
    #[cfg(any(all(target_os = "macos", feature = "metal"), feature = "cuda"))]
    let on_device = plan.allows_weight(&reg_name);
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if on_device {
        if let Some(mps) = crate::metal::MpsState::get() {
            if matches!(
                ttype,
                TensorType::Q4_0
                    | TensorType::Q4_1
                    | TensorType::Q4_K
                    | TensorType::Q5_0
                    | TensorType::Q5_1
                    | TensorType::Q5_K
                    | TensorType::Q6_K
                    | TensorType::Q8_0
            ) {
                mps.register_weight(&reg_name, tensor.data());
                device_bytes.set(device_bytes.get() + tensor.data().len());
            } else if matches!(ttype, TensorType::F32 | TensorType::F16 | TensorType::BF16) {
                // #164: f16 weights register raw (2 B/element) — the Metal
                // matmul/embed kernels promote in-register, so an f16 norm can
                // never reach a `d*2` buffer (1-D tensors stay f32 per the file
                // contract). The F32 arm is the norms/biases.
                //
                // #208: bf16 registers raw the same way, and its kernel pair
                // (`kernel_bf16_f32_matmul` + `kernel_get_rows_bf16`, selected by
                // the `TensorType::BF16` arms of `quant_matmul_f32_on_gpu_buf` /
                // `embed_tokens_gpu`) is what makes registering it safe: the
                // dispatch ladder's `_` fallback would otherwise read the 2 B
                // words as Q4_0 blocks. The type is admitted here only because
                // that kernel exists — the kernel-exactness gate
                // `metal::tests::bf16_matmul_matches_the_exact_shift_reference`
                // is the proof.
                mps.register_weight(&reg_name, tensor.data());
                device_bytes.set(device_bytes.get() + tensor.data().len());
            }
        }
    }
    #[cfg(feature = "cuda")]
    if on_device {
        if let Some(cuda) = crate::cuda::CudaState::get() {
            // #167: one shared rule for both architectures — see `models::weight_reg`
            // for the dispatch and for why the q4_K `W_dsc` plane (r59/#165) and the
            // f16 arm (#141) live there instead of in a per-loader copy. The failure
            // mode this closes is real: the two copies had already drifted twice.
            // #208 adds `TensorType::BF16` to that same shared rule (the CUDA half;
            // the Metal arm above admits it in the same change, now that its kernel
            // pair exists).
            crate::models::weight_reg::register_cuda_weight(
                cuda,
                &reg_name,
                ttype,
                tensor.data(),
                &tensor.shape,
                crate::gguf::ggml_n_dims(&ti.ne) as usize,
                crate::models::weight_reg::q5k_matmul_consumer(&ti.name, has_separate_output),
                decode_plane_consumer,
            );
            device_bytes.set(device_bytes.get() + tensor.data().len());
        }
    }

    // A CPU-only build compiles both registration blocks out; the parameters stay part of
    // the signature (the filter is the contract) and the plan still reaches the model.
    #[cfg(not(any(all(target_os = "macos", feature = "metal"), feature = "cuda")))]
    let _ = (plan, device_bytes);

    tensor
}

/// E5 S2: the weight bytes each transformer block will register, measured from the **GGUF
/// index** (type and shape) before anything is loaded — the `auto` fit has to decide the plan
/// before the first registration, because the registration filter *is* the plan.
///
/// The fused concat copies (`blk.{i}.attn_qkv` / `blk.{i}.ffn_gu`) and the extra device planes
/// (padded Q6_K, the q8_0 p32 split, the q4_K dsc pair) are *not* in this number: they are
/// built while loading. That is what the fit's reserve is for, and an underestimate still ends
/// as a loud E4 refusal at the first forward, never as a silent overcommit.
fn block_weight_bytes(model: &crate::gguf::GgufModel, n_layer: usize) -> Vec<usize> {
    let mut bytes = vec![0usize; n_layer];
    for part in &model.parts {
        for ti in &part.ctx.info {
            if let Some(i) = crate::graph::offload::block_of(&ti.name) {
                if i < n_layer {
                    bytes[i] += ti.nbytes();
                }
            }
        }
    }
    bytes
}

// ============================================================
// Architecture loader
// ============================================================

pub fn load(
    model: &crate::gguf::GgufModel,
    ns: &str,
    offload: crate::graph::offload::OffloadRequest,
) -> Result<super::Qwen2Model, String> {
    #[cfg(feature = "cuda")]
    // Initialize CUDA BEFORE registering any weight: init() blocks while
    // another thread is mid-init, so the per-tensor `CudaState::get()` below
    // can never flip None→Some partway through the load. A partial
    // registration would make the forward gate flip between steps and mix
    // CPU/CUDA assignment against persistent (CPU-allocated) KV regions.
    crate::cuda::CudaState::init();
    // Serialize weight registration against other threads' loads (same-named
    // tensors across architectures) and against graph tests that hold this
    // lock across several forwards.
    #[cfg(feature = "cuda")]
    let _model_load_guard = crate::cuda::CudaState::model_load_guard();
    // [#758] start the model registration the next weight registrations are
    // tagged with. It also carries the [#745] model identity, so a same-name+size
    // entry from another model is replaced rather than reused.
    // The returned registration is the model's handle on its device
    // allocations: dropping the last clone releases them (or retires them while a
    // captured graph holds a lease — ADR-0078).
    #[cfg(feature = "cuda")]
    let cuda_registration =
        crate::cuda::CudaState::get().map(|cuda| cuda.begin_model(model.fingerprint));
    let ctx = &model.parts[0].ctx;
    let mut hparams = hparams_from_gguf(ctx).ok_or_else(|| {
        "GGUF metadata: cannot determine hparams (qwen2.*/llama.* embedding_length, \
         attention.head_count, block_count, feed_forward_length)"
            .to_string()
    })?;
    let n_layer = hparams.n_layer as usize;

    // E5: how many blocks the device may hold, resolved **before the first weight is
    // registered** — the registration filter *is* the plan, so a block the plan leaves on
    // the CPU must never be copied to the device. The request is the CLI's `--gpu-layers`
    // or `MINFER_GPU_LAYERS`; a spelling that is not a block count fails the load loudly
    // (`graph::offload::resolve`), because an ignored offload request is indistinguishable
    // from an offload that did not work.
    let env_request = crate::config::get().gpu_layers.clone();
    // The CLI's explicit request wins; `Default` reads the environment (E5 S1).
    let request = match offload {
        offload::OffloadRequest::Default => {
            match offload::OffloadRequest::parse(env_request.as_deref()) {
                Ok(r) => r,
                Err(e) => return Err(e),
            }
        }
        explicit => explicit,
    };
    let (plan, offload_source) = match request {
        // E5 S2: `auto` measures the budget against the model's per-block weight sizes, taken
        // from the GGUF index — the fit has to happen *before* the first registration, because
        // the registration filter is the plan.
        offload::OffloadRequest::Auto | offload::OffloadRequest::AutoWithBudget(_) => {
            let per_block = block_weight_bytes(model, n_layer);
            let mem = crate::models::device_memory();
            // #185: an explicit budget wins and is read from the *argument*, never
            // from the process environment — the environment is shared, so a test
            // that set it changed what a concurrently loading test computed.
            let explicit_mib = request.budget_mib();
            let cap = explicit_mib
                .map(|mib| mib.to_string())
                .or_else(|| crate::config::get().gpu_mem.clone());
            let budget = match offload::weight_budget(&mem, cap.as_deref()) {
                Ok(b) => b,
                Err(e) => return Err(e),
            };
            // A quarter of the weight budget is held back for the KV arenas and the activation
            // pool: those are sized per graph, not per load, so the fit cannot measure them —
            // and a prompt that needs more than the reserve is refused by the E4 activation
            // gate (loudly) rather than silently swapping.
            let reserve = budget / 4;
            let k = offload::fit_blocks(budget, &per_block, reserve);
            (
                offload::OffloadPlan {
                    gpu_layers: k,
                    n_layers: n_layer,
                },
                match explicit_mib {
                    Some(mib) => offload::auto_source_explicit(k, n_layer, budget, reserve, mib),
                    None => offload::auto_source(k, n_layer, budget, reserve, &mem, cap.as_deref()),
                },
            )
        }
        other => {
            let source = other.source(env_request.as_deref());
            let plan = match other.plan(
                env_request.as_deref(),
                n_layer,
                crate::models::device_available(),
            ) {
                Ok(p) => p,
                Err(e) => return Err(e),
            };
            (plan, source)
        }
    };
    // Device bytes the offloaded weights actually occupy, counted as they are registered.
    // A `Cell` because the two tensor-loading closures below both borrow it.
    let device_bytes = std::cell::Cell::new(0usize);

    // KV cache element type: the **engine's** resolved format carries the GPU auto
    // policy (#153, `kvformat::auto_device_format`) and `MINFER_CACHE_TYPE` override,
    // and reaches the device kernels from `models::load_model_configured` through
    // `GraphAllocator::set_kv_format` — per engine on CPU, CUDA **and** Metal since
    // #44 part (b) (the process-wide `metal::set_kv_cache_type` is gone). Nothing is
    // primed here; the format is stamped when the graph is built.

    // Zero-copy weight registration: tell the Metal backend about each mmap'd
    // part (page-aligned base) BEFORE any weight is registered, so weights are
    // wrapped as (buffer, offset) into the part buffer instead of being copied.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let metal_registration = crate::metal::MpsState::get().map(|mps| mps.begin_registration());
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(mps) = crate::metal::MpsState::get() {
        for part in &model.parts {
            mps.register_part(part.data(), part.bytes.clone());
        }
    }

    // Merged tensor index across all split parts (llama.cpp weights_map): each
    // tensor lives in the part that lists it, read from that part's own data.
    let mut tensor_map =
        std::collections::HashMap::<String, (usize, &crate::gguf::GgufTensorInfo)>::new();
    for (pi, part) in model.parts.iter().enumerate() {
        for ti in &part.ctx.info {
            tensor_map.insert(ti.name.clone(), (pi, ti));
        }
    }
    // #1031: a separate `output.weight` means `token_embd.weight` is embedding-
    // only, so its Q5_K W_dsc plane is not built; tied embeddings keep it.
    let has_separate_output = tensor_map.contains_key(tn::OUTPUT);
    // #1038: size the optional weight-plane budget against the raw weights this
    // load will register, so an early plane can never make a later raw weight
    // registration fail, and the quarter-device reserve for KV/activations is
    // accounted before the first plane is considered.
    #[cfg(feature = "cuda")]
    if let Some(cuda) = crate::cuda::CudaState::get() {
        let cfg = crate::config::get();
        let raw = crate::models::weight_reg::cuda_registered_weight_bytes(
            model,
            ns,
            plan,
            cfg.fuse_qkv,
            cfg.fuse_ffn,
        );
        cuda.begin_optional_plane_plan(raw);
    }
    // #1151/#1225: a tensor whose nt==1 decode matmul is served by a fused
    // concat gets no q4k_dpl or q80_p32 plane (the concat owns the matmul and
    // gets the plane through `register_cuda_concat_weight`).
    let mut decode_plane_shadowed = crate::models::weight_reg::q4k_dpl_shadowed_names(
        &tensor_map,
        hparams.n_layer as usize,
        plan,
        crate::config::get().fuse_qkv,
        crate::config::get().fuse_ffn,
    );
    decode_plane_shadowed.extend(crate::models::weight_reg::q80_p32_shadowed_names(
        &tensor_map,
        hparams.n_layer as usize,
        plan,
        crate::config::get().fuse_qkv,
        crate::config::get().fuse_ffn,
    ));
    let load_one = |n: &str| -> Option<Tensor> {
        tensor_map.get(n).map(|(pi, ti)| {
            let part = &model.parts[*pi];
            load_tensor(
                &part.ctx,
                &part.bytes,
                ti,
                ns,
                plan,
                has_separate_output,
                !decode_plane_shadowed.contains(&ti.name),
                &device_bytes,
            )
        })
    };
    let load_ti = |(pi, ti): &(usize, &crate::gguf::GgufTensorInfo)| -> Tensor {
        let part = &model.parts[*pi];
        load_tensor(
            &part.ctx,
            &part.bytes,
            ti,
            ns,
            plan,
            has_separate_output,
            !decode_plane_shadowed.contains(&ti.name),
            &device_bytes,
        )
    };

    // #724: the `llama3` rope-scaling table, resolved before the first weight is
    // read. A file that declares a scaling this engine does not implement is
    // refused **here**, by name — the alternative is to apply the wrong rope at
    // every position and call it a numerics bug later.
    let arch = ctx
        .get_key_val_str("general.architecture")
        .unwrap_or_default();
    match crate::models::rope_scaling::resolve(
        &model.parts,
        &tensor_map,
        &arch,
        hparams.n_embd_head() as usize,
        hparams.n_layer as usize,
        hparams.rope_freq_base,
        tn::rope_freqs,
    ) {
        Ok(table) => hparams.rope_freqs = table,
        Err(e) => return Err(e),
    }

    // Token embedding
    let tok_embd = load_one(tn::TOKEN_EMBD)
        .ok_or_else(|| format!("missing tensor `{}` (token embedding)", tn::TOKEN_EMBD))?;

    // Output norm
    let output_norm = load_one(tn::OUTPUT_NORM);

    // Output weight (with weight tying fallback)
    let output = load_one(tn::OUTPUT).unwrap_or_else(|| tok_embd.clone());

    // Output bias (optional)
    let output_b = load_one(tn::OUTPUT_BIAS);

    // Per-layer weights
    let n_layer = hparams.n_layer as usize;
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let mut layer = crate::models::qwen2::loader::LayerWeights::new();

        if let Some(ti) = tensor_map.get(&tn::attn_norm(i)) {
            layer.attn_norm = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::attn_q(i)) {
            layer.wq = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::attn_q_bias(i)) {
            layer.bq = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::attn_k(i)) {
            layer.wk = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::attn_k_bias(i)) {
            layer.bk = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::attn_v(i)) {
            layer.wv = Some(load_ti(ti));
        }

        // Fused QKV projection (nt==1 decode): concatenate Wq/Wk/Wv along the
        // output (row) dim into one GPU buffer so a single matmul produces
        // q+k+v. Only registered when the three weights share a matmul
        // (same quant type + same input dim); layer_gpu falls back to three
        // separate matmuls otherwise.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if plan.on_device(i) {
            if let Some(mps) = crate::metal::MpsState::get() {
                if let (Some(wq), Some(wk), Some(wv)) = (&layer.wq, &layer.wk, &layer.wv) {
                    if let Some(data) = crate::metal::concat_rows(&[wq, wk, wv]) {
                        mps.register_weight(&format!("{ns}blk.{i}.attn_qkv"), &data);
                    }
                }
            }
        }
        // D3-8: Fused QKV projection (nt==1 decode) — CUDA registration
        // (mirror of the Metal block above; 7e⑤ ffn_gu pattern). The concat
        // rows go through register_weight (block-quant types) or the padded
        // repack (Q6_K: 210→224-byte slots), matching what
        // matmul_f32_ptr_layout dispatches on via is_weight_padded. Gated on
        // MINFER_NO_FUSE_QKV like the build-side decision (the A/B control
        // then also skips the ~0.9 GiB of concat weights at 14B).
        #[cfg(feature = "cuda")]
        if plan.on_device(i) {
            if let Some(cuda) = crate::cuda::CudaState::get() {
                if let (Some(wq), Some(wk), Some(wv)) = (&layer.wq, &layer.wk, &layer.wv) {
                    let fuse = crate::config::get().fuse_qkv;
                    if fuse {
                        if let Some(data) = crate::cuda::concat_rows(&[wq, wk, wv]) {
                            let name = format!("{ns}blk.{i}.attn_qkv");
                            crate::models::weight_reg::register_cuda_concat_weight(
                                cuda,
                                &name,
                                wq.ttype,
                                &data,
                                (wq.shape[1] + wk.shape[1] + wv.shape[1]) as usize,
                                wq.shape[0] as usize,
                            );
                        }
                    }
                }
            }
        }
        if let Some(ti) = tensor_map.get(&tn::attn_v_bias(i)) {
            layer.bv = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::attn_out(i)) {
            layer.wo = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::ffn_norm(i)) {
            layer.ffn_norm = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::ffn_gate(i)) {
            layer.ffn_gate = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::ffn_up(i)) {
            layer.ffn_up = Some(load_ti(ti));
        }
        if let Some(ti) = tensor_map.get(&tn::ffn_down(i)) {
            layer.ffn_down = Some(load_ti(ti));
        }

        // Fused FFN gate+up (nt==1 decode): one matmul produces both gate and
        // up from a concatenated weight (same pattern as attn_qkv).
        // Gated like the build-side fusion decision (nf ≤ 16384): the 7B's
        // nf = 18944 concat would otherwise hold ~2.0 GiB of weights no node
        // ever reads (Phase 8 review). Memory-footprint-only change.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if plan.on_device(i) {
            if let Some(mps) = crate::metal::MpsState::get() {
                if let (Some(fg), Some(fu)) = (&layer.ffn_gate, &layer.ffn_up) {
                    let fuse = fg.shape[1] <= 16384 && crate::config::get().fuse_ffn;
                    if fuse {
                        if let Some(data) = crate::metal::concat_rows(&[fg, fu]) {
                            mps.register_weight(&format!("{ns}blk.{i}.ffn_gu"), &data);
                        }
                    }
                }
            }
        }
        // 7e⑤: Fused FFN gate+up (nt==1 decode) — CUDA registration. The
        // concat rows go through register_weight (block-quant types) or the
        // padded repack (Q6_K: 210→224-byte slots for aligned uint4 loads),
        // matching what matmul_f32_ptr_layout dispatches on.
        // Gated like the build-side fusion decision (nf ≤ 16384; the 7B's
        // nf = 18944 concat would otherwise waste ~2 GiB of VRAM on weights
        // no graph node ever reads — 7e⑤ review finding).
        #[cfg(feature = "cuda")]
        if plan.on_device(i) {
            if let Some(cuda) = crate::cuda::CudaState::get() {
                if let (Some(fg), Some(fu)) = (&layer.ffn_gate, &layer.ffn_up) {
                    let nf = fg.shape[1] as usize;
                    let fuse_ffn = nf <= 16384 && crate::config::get().fuse_ffn;
                    if fuse_ffn {
                        if let Some(data) = crate::cuda::concat_rows(&[fg, fu]) {
                            crate::models::weight_reg::register_cuda_concat_weight(
                                cuda,
                                &format!("{ns}blk.{i}.ffn_gu"),
                                fg.ttype,
                                &data,
                                (fg.shape[1] + fu.shape[1]) as usize,
                                fg.shape[0] as usize,
                            );
                        }
                    }
                }
            }
        }
        layers.push(layer);
    }

    // Override n_kv_embd from layer 0 K weight's actual output dimension
    if let Some((_, ti)) = tensor_map.get(&tn::attn_k(0)) {
        hparams.n_kv_embd = ti.ne[1];
    }

    // r59 rider: pre-warm the CUDA launch path OUTSIDE the measured prefill
    // window (kernel module load, MmqCache scratch planes, pinned readback).
    #[cfg(feature = "cuda")]
    if let Some(cuda) = crate::cuda::CudaState::get() {
        cuda.prewarm_prefill();
    }

    let mut model = super::Qwen2Model {
        hparams,
        tok_embd: Some(tok_embd),
        output_norm,
        output: Some(output),
        output_b,
        layers,
        ns: ns.to_string(),
        offload: crate::models::OffloadState {
            plan,
            device_bytes: device_bytes.get(),
            source: offload_source,
        },
        // C4 per-engine: the loader stamps the resolved format after `device()` is
        // known (`models::load_model_configured`); F32 until then.
        kv_format: crate::graph::kvformat::KvFormat::F32,
        #[cfg(feature = "cuda")]
        cuda: cuda_registration,
        #[cfg(all(target_os = "macos", feature = "metal"))]
        metal: metal_registration,
    };

    // E5: verify the plan against what actually got registered. `device()` answers "can the
    // offloaded blocks run there?"; if not, the plan drops to CPU-only and says so — a
    // partial offload whose blocks cannot run on the device would either fail at execute
    // time or silently waste the very memory the plan exists to save.
    if !model.offload.plan.is_cpu_only()
        && super::graph::Qwen2Graph::device(&model) == crate::models::Device::Cpu
    {
        let asked = model.offload.plan.gpu_layers;
        let source = model.offload.source.clone();
        model.offload = crate::models::OffloadState::cpu_only(n_layer);
        // A placement nobody can see is a placement nobody can debug: the CLI
        // prints `offload_report()`, so the fallback travels in the report rather
        // than on stderr from the library (#763 S3).
        model.offload.source = format!(
            "{source} — {asked} block(s) were asked onto the device, but their weights are not usable there; running on CPU"
        );
    }

    // 8p: warm the persistent per-weight f16 dequant cache at load (one
    // dequant per matmul weight, outside the first prefill's timing).
    // Only for models big enough to amortize the +2 B/element resident
    // copy: small fixtures keep the exact pre-8p memory footprint.
    #[cfg(feature = "cuda")]
    if let Some(cuda) = crate::cuda::CudaState::get() {
        let warm: Vec<(&Option<crate::tensor::Tensor>, String)> = model
            .layers
            .iter()
            .enumerate()
            .flat_map(|(i, l)| {
                [
                    (&l.wq, tn::attn_q(i)),
                    (&l.wk, tn::attn_k(i)),
                    (&l.wv, tn::attn_v(i)),
                    (&l.wo, tn::attn_out(i)),
                    (&l.ffn_gate, tn::ffn_gate(i)),
                    (&l.ffn_up, tn::ffn_up(i)),
                    (&l.ffn_down, tn::ffn_down(i)),
                ]
            })
            .collect();
        let warm_bytes: usize = warm
            .iter()
            .filter_map(|(t, _)| t.as_ref())
            .map(|t| t.data.len())
            .sum();
        // R1: with the int8 MMQ prefill GEMM active the f16 cache would be
        // dead weight (MMQ streams raw quantized bytes) — skip the warm pass.
        let warmable = warm_bytes >= crate::cuda::W16_ENABLE_BYTES && !cuda.mmq_active();
        if warmable {
            cuda.enable_w16_cache();
        }
        for (t, name) in &warm {
            if warmable {
                if let Some(t) = t {
                    cuda.warm_w16(name, t);
                }
            }
        }
        if warmable {
            if let Some(out) = &model.output {
                cuda.warm_w16(tn::OUTPUT, out);
            }
        }
    }
    Ok(model)
}

#[cfg(test)]
mod tests;
