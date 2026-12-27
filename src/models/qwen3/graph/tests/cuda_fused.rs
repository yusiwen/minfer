//! #200: the Qwen3 fused decode QKV spine on CUDA.
//!
//! `Op::FusedQkvNorm` (one concat matmul + the per-head Q/K RMSNorm + the
//! no-bias rope/store epilogue) was Metal-only until #200. This gate is the
//! CUDA arm of the property the Metal test
//! (`fused_qkv_norm_matches_unfused_decode`) pins, and it runs it on **two
//! engines**: the default f32 KV and a packed q8_0 one, loaded through
//! `load_model_configured`'s explicit cache type — no `MINFER_CACHE_TYPE`
//! mutation, no process global (#99, #153).
//!
//! The comparison class is **bit equality**, which CUDA can demand where Metal
//! cannot: the concat matmul (od_total rows in one launch) and the three separate
//! matmuls reduce each output row with the same fixed thread mapping, independent
//! of the launch's row count, so the fused logits are the unfused chain's exactly
//! (measured 0.0 on GB10). Metal's twin records ~1e-3 for Q8_0 because its concat
//! grouping does change the per-row reduction, and there it asserts greedy
//! identity plus a 1e-2 bound instead. The kernel's own bytes are pinned one
//! level down by `cuda_qkv_norm_epilogue_matches_the_cpu_quantizer` (the store's
//! quantizer over the host's rope).
//!
//! The whole module is `#[cfg(feature = "cuda")]` (declared that way in the
//! parent): a CPU-only build has no fused CUDA arm to gate, and a no-op test
//! would only inflate the CPU suite's count.

use super::*;

/// Path to the locally cached Qwen3-0.6B Q4_K_M (q4_K q/k + q6_K v — the
/// mixed-quant cell of issue #1109).
fn cached_q4km_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    let mut p = std::path::PathBuf::from(home);
    p.push(".cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF/qwen3-0.6b-q4_k_m.gguf");
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

/// QKV-spine kernel launches a decode graph implies, counted from the builder's
/// node vocabulary and the CUDA backend's documented dispatch:
/// - an `attn_q/k/v.weight` `MatMul` = 1 (decode MMVQ);
/// - `QkNorm` = 1 (`rms_norm_f32`), `RoPE` = 1 (`rope_f32`);
/// - `KvcacheStore` = 2 (one `store_kv_*` launch for K and one for V);
/// - `FusedQkvNorm` = the caller-supplied per-class count. The concat arm is 4
///   (concat matmul + two `rms_norm` + the epilogue) or 5 when its concat
///   matmul takes the MMVQ path: the node clears the `MmqCache` its preceding
///   `rms_norm` filled, so that matmul pays a standalone quantize; the f32
///   kernel (A2000 tier) needs none. The mixed arm (#1109) is 4 (three separate
///   matmuls + the one fused norm/rope/store epilogue) with default decode
///   A-fuse, because the preserved cache makes the first matmul a hit.
///
/// With `MINFER_NO_DECODE_A_FUSE=1`, a node whose downstream MMVQ matmul misses
/// the (empty) cache pays one standalone quantize; the caller adds that to both
/// the unfused and mixed counts. The nsys census remains the authority on the
/// absolute launch count.
fn qkv_spine_launches(
    g: &crate::graph::ComputeGraph,
    concat_launches: usize,
    mixed_launches: usize,
) -> usize {
    use crate::graph::ops::{FusedQkvNormWeights, NodeMeta, Op};
    g.nodes
        .iter()
        .map(|n| match &n.op {
            Op::MatMul { .. } => match &n.meta {
                NodeMeta::MatMul(m)
                    if m.weight_name.ends_with("attn_q.weight")
                        || m.weight_name.ends_with("attn_k.weight")
                        || m.weight_name.ends_with("attn_v.weight") =>
                {
                    1
                }
                _ => 0,
            },
            Op::QkNorm { .. } | Op::RoPE { .. } => 1,
            Op::KvcacheStore { .. } => 2,
            Op::FusedQkvNorm { .. } => match &n.meta {
                NodeMeta::FusedQkvNorm(m) => match &m.weights {
                    FusedQkvNormWeights::Concat { .. } => concat_launches,
                    FusedQkvNormWeights::Mixed { .. } => mixed_launches,
                },
                _ => 0,
            },
            _ => 0,
        })
        .sum()
}

/// Raw f32-word bits of the first `n_written` KV cells of one region.
///
/// On the CUDA backend a non-packed cell is contiguous from the region base at
/// its physical stride: `nkt` f32 words for f32, or `nkt / 2` f32 words for f16
/// (the stores and attention kernels address halves at `cell * nkt + j`, so the
/// f16 payload occupies the front `nkt * n_ctx / 2` words of the f32-shaped
/// region). Words past the written cells are not compared (never written).
fn kv_payload_bits(region: &[f32], n_written: usize, cell_words: usize) -> Vec<u32> {
    let n = n_written * cell_words;
    assert!(
        region.len() >= n,
        "KV region has {} words, need {n} for {n_written} cells of {cell_words} words",
        region.len()
    );
    region[..n].iter().map(|x| x.to_bits()).collect()
}

/// Fused vs `MINFER_NO_FUSE_QKV=1` on the device, f32 and q8_0 KV.
///
/// `MINFER_NO_FUSE_QKV` is process-wide, so this gate assumes the serial CUDA
/// suite (`scripts/cuda_test.sh`); the Metal twin makes the same assumption.
#[test]
fn fused_qkv_norm_matches_unfused_decode_on_cuda() {
    use crate::graph::ops::{FusedQkvNormWeights, NodeMeta, Op};
    use crate::graph::params::{CParams, GraphParams, GraphType};
    use crate::models::{Device, ModelDef};

    let Some(path) = cached_model_path() else {
        eprintln!("Qwen3-0.6B q8_0 not cached; skipping the #200 gate");
        return;
    };
    let gguf = crate::gguf::load_gguf_model(&path).expect("parse GGUF");
    let tok = crate::tokenizer::Tokenizer::load(&gguf.parts[0].ctx).expect("tokenizer load");
    let ids = tok.encode("The capital of France is");
    assert!(!ids.is_empty());
    let positions: Vec<usize> = (0..ids.len()).collect();

    for cache_type in [None, Some("q8_0")] {
        let tag = cache_type.unwrap_or("default-f32");
        let model = crate::models::load_model_configured(
            &gguf,
            "",
            crate::graph::offload::OffloadRequest::Default,
            cache_type,
        )
        .expect("load a #200 gate engine");
        assert_eq!(
            model.device(),
            Device::Cuda,
            "[{tag}] the #200 gate needs the CUDA path; a device-gate fallback would \
             report a CPU number as a device one"
        );
        let q3: &Qwen3Model = model
            .as_any()
            .downcast_ref::<Qwen3Model>()
            .expect("qwen3 model");
        if cache_type == Some("q8_0") {
            assert_eq!(
                q3.kv_format,
                crate::graph::kvformat::KvFormat::Q8_0,
                "[{tag}] the engine must carry the format it was asked for"
            );
        }
        let n_ctx = q3.hparams.max_seq_len as usize;
        let nt = ids.len();

        // --- node presence (build only, no execute) ---
        let cparams = CParams {
            n_ctx,
            flash_attn: false,
            explicit_span: false,
            kv_map: false,
            gpu: true,
            gpu_layers: usize::MAX, // E5 fixture: no offload limit
            kv_format: q3.kv_format,
            fuse_qkv: true,
            fuse_ffn: false,
        };
        let params = GraphParams {
            n_tokens: 1,
            n_out: 1,
            gtype: GraphType::Decode,
            cparams,
            weights_version: 1,
        };
        let fg = Qwen3Graph::build(q3, &params);
        assert!(
            fg.nodes
                .iter()
                .any(|n| matches!(n.op, Op::FusedQkvNorm { .. })),
            "[{tag}] decode graph with fuse_qkv=true must contain FusedQkvNorm on CUDA"
        );
        // #1109: the homogeneous Q8_0 engine must stay on the concat class —
        // no mixed-quant descriptor is built, and the mixed epilogue path is
        // not entered (launch- and byte-identical to its #200 baseline).
        let fused_nodes: Vec<_> = fg
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::FusedQkvNorm { .. }))
            .collect();
        assert_eq!(
            fused_nodes.len(),
            q3.layers.len(),
            "[{tag}] every layer must fuse on the homogeneous Q8_0 path"
        );
        assert!(
            fused_nodes.iter().all(|n| matches!(
                &n.meta,
                NodeMeta::FusedQkvNorm(m)
                    if matches!(&m.weights, FusedQkvNormWeights::Concat { .. })
            )),
            "[{tag}] Qwen3 Q8_0 must stay homogeneous concat FusedQkvNorm (#1109 mixed \
             descriptor is CUDA mixed-quant only)"
        );
        let ug = Qwen3Graph::build(
            q3,
            &GraphParams {
                cparams: CParams {
                    fuse_qkv: false,
                    ..cparams
                },
                ..params.clone()
            },
        );
        assert!(
            !ug.nodes
                .iter()
                .any(|n| matches!(n.op, Op::FusedQkvNorm { .. })),
            "[{tag}] decode graph with fuse_qkv=false must NOT contain FusedQkvNorm"
        );

        // --- numeric A/B: the default (fused) vs `fuse_qkv: false` ---
        let mut a = GraphCache::new();
        let pa = Qwen3Graph::forward_cached(q3, &ids, &positions, 1, n_ctx, &mut a);
        let next = argmax(&pa);
        let da = Qwen3Graph::forward_cached(q3, &[next], &[nt], 1, n_ctx, &mut a);
        {
            let (g, _) = a.current().unwrap();
            assert!(
                g.nodes
                    .iter()
                    .any(|n| matches!(n.op, Op::FusedQkvNorm { .. })),
                "[{tag}] the default decode graph must be fused"
            );
        }

        let mut b = GraphCache::new();
        let (pb, db) = crate::config::with_config(
            crate::config::EngineConfig {
                fuse_qkv: false,
                ..Default::default()
            },
            || {
                let pb = Qwen3Graph::forward_cached(q3, &ids, &positions, 1, n_ctx, &mut b);
                let next = argmax(&pb);
                let db = Qwen3Graph::forward_cached(q3, &[next], &[nt], 1, n_ctx, &mut b);
                (pb, db)
            },
        );
        {
            let (g, _) = b.current().unwrap();
            assert!(
                !g.nodes
                    .iter()
                    .any(|n| matches!(n.op, Op::FusedQkvNorm { .. })),
                "[{tag}] the fuse_qkv=false decode graph must be unfused"
            );
        }

        // prefill never fuses (nt>1): both graphs run the same nodes, so this
        // isolates the decode-only divergence the two arms below pin.
        assert_eq!(
            pa, pb,
            "[{tag}] prefill a/b must be bit-identical; the fused node is decode-only"
        );

        // CUDA's concat matmul is bit-identical to the three separate ones: each
        // output row's dot is computed by the same fixed thread mapping,
        // independent of how many rows the launch has (unlike Metal, where the
        // grouping moves the Q8_0 result by ~1e-3 — see the Metal twin's comment).
        // Measured 0.0 on GB10; a non-zero value here means the matmul dispatch
        // changed its per-row reduction, which is a numerics change worth
        // stopping on.
        assert_eq!(
            argmax(&da),
            argmax(&db),
            "[{tag}] fused vs unfused decode must select the same next token"
        );
        assert_eq!(
            da, db,
            "[{tag}] fused vs unfused decode logits must be bit-identical on CUDA"
        );
        eprintln!("[#200 {tag}] prefill and decode logits are bit-identical");
    }
}

/// #1109: Qwen3-0.6B Q4_K_M mixed-quant decode QKV spine.
///
/// The mixed `Op::FusedQkvNorm` runs three separate matmuls into the q|k|v
/// sections of the output buffer, then one fused per-head Q/K RMSNorm + no-bias
/// RoPE + KV-store epilogue (`attn_norm_rope_store_f32`). This gate pins, on
/// the device:
/// - topology: the cached file follows llama.cpp's Q4_K_M recipe — 14 layers
///   are mixed (q4_K q/k + q6_K v) and 14 are homogeneous q4_K (which already
///   take the concat `FusedQkvNorm` path on master). Every layer builds one
///   `FusedQkvNorm` of the right class (no `QkNorm` / `RoPE` / `KvcacheStore` /
///   QKV `MatMul` nodes). Against `fuse_qkv: false`, QKV-spine launches fall by
///   ≥100/token (GB10: 252 → 126, i.e. −126; A2000 tier: 252 → 112); the
///   incremental #1109 saving against master — which already fuses the concat
///   layers — is 5 launches × the 14 mixed layers = 70. A packed q8_0 KV graph
///   keeps the concat fusion and falls back to the unfused chain for the mixed
///   layers;
/// - numerics: fused vs `fuse_qkv: false` prefill and 8 greedy decode steps
///   produce bit-identical logits and argmax tokens, and every layer's written
///   K/V cell payloads are bit-identical, for both f16 (the Qwen3-0.6B default
///   on CUDA) and f32 KV.
#[test]
fn mixed_quant_fused_qkv_norm_matches_unfused_decode_on_cuda() {
    use crate::graph::kvformat::KvFormat;
    use crate::graph::ops::{FusedQkvNormWeights, NodeMeta, Op};
    use crate::graph::params::{CParams, GraphParams, GraphType};
    use crate::models::Device;

    let Some(path) = cached_q4km_path() else {
        eprintln!("Qwen3-0.6B q4_k_m not cached; skipping the #1109 gate");
        return;
    };
    let gguf = crate::gguf::load_gguf_model(&path).expect("parse GGUF");
    let tok = crate::tokenizer::Tokenizer::load(&gguf.parts[0].ctx).expect("tokenizer load");
    let ids = tok.encode("The capital of France is");
    assert!(!ids.is_empty());
    let positions: Vec<usize> = (0..ids.len()).collect();
    let nt = ids.len();
    // Run a short greedy decode sequence so the gate covers argmax/greedy
    // identity across several steps, not just one. The arena is small enough
    // that every layer's KV readback stays cheap.
    let n_decode = 8usize;
    let n_ctx = 32usize;
    assert!(
        nt + n_decode <= n_ctx,
        "the prompt needs room for prefill + {n_decode} decode rows"
    );
    // prefill rows 0..nt-1, then the decode rows nt..nt+n_decode-1
    let n_written = nt + n_decode;

    let op_count = |g: &crate::graph::ComputeGraph, f: &dyn Fn(&Op) -> bool| {
        g.nodes.iter().filter(|n| f(&n.op)).count()
    };

    // f16 is Qwen3-0.6B's CUDA default (28 * 1024 >= 8192) and the README bench
    // cell; f32 is the other non-packed arm. A packed q8_0 cache keeps the
    // unfused chain (its mixed epilogue has no packed arm) and is checked
    // graph-only below.
    for cache_type in [Some("f16"), Some("f32")] {
        let tag = cache_type.unwrap();
        let model = crate::models::load_model_configured(
            &gguf,
            "",
            crate::graph::offload::OffloadRequest::Default,
            cache_type,
        )
        .expect("load a #1109 gate engine");
        assert_eq!(
            model.device(),
            Device::Cuda,
            "[{tag}] the #1109 gate needs the CUDA path; a device-gate fallback would \
             report a CPU number as a device one"
        );
        let q3: &Qwen3Model = model
            .as_any()
            .downcast_ref::<Qwen3Model>()
            .expect("qwen3 model");
        let expected_format = if tag == "f16" {
            KvFormat::F16
        } else {
            KvFormat::F32
        };
        assert_eq!(
            q3.kv_format, expected_format,
            "[{tag}] the engine must carry the format it was asked for"
        );
        let n_layer = q3.layers.len();
        let nh = q3.hparams.n_head as usize;
        let hd = q3.hparams.n_embd_head() as usize;
        let nkt = q3.hparams.n_kv_embd as usize;
        let ne = q3.hparams.n_embd as usize;
        let expected_mixed = q3
            .layers
            .iter()
            .filter(|l| Qwen3Graph::qkv_mixed_available(&l.wq, &l.wk, &l.wv, ne, nh * hd, nkt))
            .count();
        // The cached Q4_K_M file follows llama.cpp's Q4_K_M recipe: the
        // `use_more_bits` layers carry q6_K attn_v (mixed q4_K/q4_K/q6_K), the
        // rest are homogeneous q4_K and already take the concat `FusedQkvNorm`
        // path on master. Derive both counts from the file, don't assume 28/0.
        assert!(
            expected_mixed > 0 && expected_mixed < n_layer,
            "[{tag}] the #1109 gate expects both weight classes in Qwen3-0.6B Q4_K_M; \
             found {expected_mixed} mixed / {n_layer} layers"
        );

        // ── graph topology (build only, no execute) ──
        let cparams = CParams {
            n_ctx,
            flash_attn: false,
            explicit_span: false,
            kv_map: false,
            gpu: true,
            gpu_layers: usize::MAX, // E5 fixture: no offload limit
            kv_format: q3.kv_format,
            fuse_qkv: true,
            fuse_ffn: false,
        };
        let params = GraphParams {
            n_tokens: 1,
            n_out: 1,
            gtype: GraphType::Decode,
            cparams,
            weights_version: 1,
        };
        let fg = Qwen3Graph::build(q3, &params);
        let mut mixed_layers: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        let mut concat_layers: std::collections::BTreeSet<usize> =
            std::collections::BTreeSet::new();
        for n in &fg.nodes {
            let (Op::FusedQkvNorm { layer }, NodeMeta::FusedQkvNorm(m)) = (&n.op, &n.meta) else {
                continue;
            };
            let l = &q3.layers[*layer];
            match &m.weights {
                FusedQkvNormWeights::Mixed {
                    q_weight,
                    k_weight,
                    v_weight,
                    q_ttype,
                    k_ttype,
                    v_ttype,
                } => {
                    // The mixed node must point at the layer's own q/k/v weights
                    // and carry their tensor types (otherwise the three matmuls
                    // would read the wrong dispatch).
                    for (got, want, what) in [
                        (q_weight, &l.wq.as_ref().unwrap().name, "q"),
                        (k_weight, &l.wk.as_ref().unwrap().name, "k"),
                        (v_weight, &l.wv.as_ref().unwrap().name, "v"),
                    ] {
                        assert_eq!(
                            got, want,
                            "[{tag}] layer {layer} mixed FusedQkvNorm {what} weight name"
                        );
                    }
                    assert_eq!(
                        (*q_ttype, *k_ttype, *v_ttype),
                        (
                            l.wq.as_ref().unwrap().ttype,
                            l.wk.as_ref().unwrap().ttype,
                            l.wv.as_ref().unwrap().ttype
                        ),
                        "[{tag}] layer {layer} mixed FusedQkvNorm tensor types"
                    );
                    mixed_layers.insert(*layer);
                }
                FusedQkvNormWeights::Concat {
                    weight,
                    weight_ttype,
                } => {
                    assert_eq!(
                        weight,
                        &format!("blk.{layer}.attn_qkv"),
                        "[{tag}] layer {layer} concat FusedQkvNorm weight name"
                    );
                    assert_eq!(
                        *weight_ttype,
                        l.wq.as_ref().unwrap().ttype,
                        "[{tag}] layer {layer} concat FusedQkvNorm tensor type"
                    );
                    concat_layers.insert(*layer);
                }
            }
        }
        assert_eq!(
            mixed_layers.len(),
            expected_mixed,
            "[{tag}] every mixed-eligible layer must build a mixed FusedQkvNorm (three \
             matmuls + one fused norm/rope/store epilogue)"
        );
        assert_eq!(
            concat_layers.len(),
            n_layer - expected_mixed,
            "[{tag}] the homogeneous layers keep the concat FusedQkvNorm class (#200)"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::FusedQkvNorm { .. })),
            n_layer,
            "[{tag}] every QKV layer must fuse, mixed or concat"
        );
        // #1109: the mixed node's first matmul must hit the MmqCache plane the
        // preceding `rms_norm` recorded. The shared `cells` input is I32, so it
        // is CPU-assigned; if the builder created it lazily beside the node it
        // would land between the pre-norm and the fused node as a CPU/CUDA split
        // boundary, where `retire` clears the cache — making the first mixed
        // layer pay a standalone quantize the unfused chain does not. Pin the
        // pre-declared order: no Input node between a mixed layer's pre-norm and
        // its FusedQkvNorm.
        for n in &fg.nodes {
            let (Op::FusedQkvNorm { layer }, NodeMeta::FusedQkvNorm(m)) = (&n.op, &n.meta) else {
                continue;
            };
            if !matches!(&m.weights, FusedQkvNormWeights::Mixed { .. }) {
                continue;
            }
            let norm_id = n.src[0];
            assert!(
                matches!(fg.node(norm_id).op, Op::RmsNorm { .. }),
                "[{tag}] mixed FusedQkvNorm layer {layer} producer is not an rms_norm"
            );
            for id in (norm_id + 1)..n.id {
                assert!(
                    !matches!(fg.node(id).op, Op::Input),
                    "[{tag}] input '{}' sits between layer {layer}'s pre-norm and its mixed \
                     FusedQkvNorm; that split boundary clears the MmqCache",
                    fg.node(id).name
                );
            }
        }
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::QkNorm { .. })),
            0,
            "[{tag}] the fused spine replaces both qk_norm launches"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::RoPE { .. })),
            0,
            "[{tag}] the fused spine replaces both rope launches"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::KvcacheStore { .. })),
            0,
            "[{tag}] the fused spine replaces both KV store launches"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::MatMul { .. })),
            4 * n_layer + 1,
            "[{tag}] the three QKV matmuls per layer are folded into FusedQkvNorm; the \
             remaining matmuls are wo/gate/up/down + lm_head"
        );

        // Per-class QKV launch counts under the current device tier / config.
        // The homogeneous layers are all Q4_K in this file; nt==1 Q4_K takes
        // MMVQ iff `ne >= q4k_decode_min_id()` (GB10: 256, A2000: 2048). The
        // concat FusedQkvNorm clears the MmqCache its preceding rms_norm filled,
        // so its concat matmul pays a standalone quantize on MMVQ; the f32
        // kernel (A2000) needs none. A mixed node is 3 matmuls + 1 epilogue,
        // with the first matmul hitting the preserved plane; with decode A-fuse
        // disabled the empty cache costs one standalone quantize, in both the
        // unfused chain and the mixed node.
        for layer in &concat_layers {
            assert_eq!(
                q3.layers[*layer].wq.as_ref().unwrap().ttype,
                crate::tensor::TensorType::Q4_K,
                "[{tag}] this launch model assumes the homogeneous Q4_K_M layers are Q4_K"
            );
        }
        let q4k_min_id = crate::cuda::CudaState::get()
            .map(|s| s.q4k_decode_min_id())
            .unwrap_or(usize::MAX);
        let q4k_mmvq = ne >= q4k_min_id && ne % 32 == 0;
        let q6k_mmvq = nkt * ne >= 100_000 && nkt % 32 == 0 && !crate::config::get().no_kq_mmvq;
        let a_fuse_extra = if crate::config::get().no_decode_a_fuse && (q4k_mmvq || q6k_mmvq) {
            1
        } else {
            0
        };
        let concat_launches = 4 + if q4k_mmvq { 1 } else { 0 };
        let mixed_launches = 4 + a_fuse_extra;
        let unfused_layer_launches = 9 + a_fuse_extra;
        let fused_expected =
            mixed_launches * expected_mixed + concat_launches * (n_layer - expected_mixed);
        let unfused_expected = unfused_layer_launches * n_layer;
        // Master already concat-fuses the homogeneous layers (same launch count
        // before and after #1109), so its QKV spine is the unfused count on the
        // mixed layers plus the fused concat count on the rest.
        let master_expected =
            unfused_layer_launches * expected_mixed + concat_launches * (n_layer - expected_mixed);
        assert_eq!(
            qkv_spine_launches(&fg, concat_launches, mixed_launches),
            fused_expected,
            "[{tag}] fused QKV launches = {expected_mixed} mixed x {mixed_launches} + {} \
             concat x {concat_launches}",
            n_layer - expected_mixed
        );

        let ug = Qwen3Graph::build(
            q3,
            &GraphParams {
                cparams: CParams {
                    fuse_qkv: false,
                    ..cparams
                },
                ..params.clone()
            },
        );
        assert_eq!(
            op_count(&ug, &|op| matches!(op, Op::FusedQkvNorm { .. })),
            0,
            "[{tag}] fuse_qkv=false decode graph must NOT contain FusedQkvNorm"
        );
        assert_eq!(
            op_count(&ug, &|op| matches!(op, Op::QkNorm { .. })),
            2 * n_layer,
            "[{tag}] the unfused graph has two qk_norm nodes per layer"
        );
        assert_eq!(
            op_count(&ug, &|op| matches!(op, Op::RoPE { .. })),
            2 * n_layer,
            "[{tag}] the unfused graph has two rope nodes per layer"
        );
        assert_eq!(
            op_count(&ug, &|op| matches!(op, Op::KvcacheStore { .. })),
            n_layer,
            "[{tag}] the unfused graph has one KV store node per layer"
        );
        assert_eq!(
            op_count(&ug, &|op| matches!(op, Op::MatMul { .. })),
            7 * n_layer + 1,
            "[{tag}] the unfused graph runs all seven matmuls per layer + lm_head"
        );
        assert_eq!(
            qkv_spine_launches(&ug, concat_launches, mixed_launches),
            unfused_expected,
            "[{tag}] the unfused spine is {unfused_layer_launches} launches per layer"
        );
        let saved = unfused_expected - fused_expected;
        assert!(
            saved >= 100,
            "[{tag}] the fused spine removes at least 100 QKV launches/token vs \
             `MINFER_NO_FUSE_QKV=1`; got {saved}"
        );
        // Master already concat-fuses the homogeneous layers, so the incremental
        // #1109 launch saving against master is the mixed layers' 9 -> 4 only
        // (the concat arm's launches are identical on master and candidate).
        let incremental = master_expected - fused_expected;
        assert_eq!(
            incremental,
            5 * expected_mixed,
            "[{tag}] incremental saving vs master must be 5 launches per mixed layer"
        );
        assert!(
            incremental >= 60,
            "[{tag}] the corrected #1109 bar is at least 60 fewer QKV launches/token vs \
             master; got {incremental}"
        );
        assert_eq!(
            ug.nodes.len() - fg.nodes.len(),
            7 * n_layer,
            "[{tag}] 9 QKV-region nodes/layer become 2 (FusedQkvNorm + KvcacheLoad)"
        );

        // The actual master baseline (before #1109) already fuses the 14
        // homogeneous layers through the concat FusedQkvNorm and leaves the 14
        // mixed layers unfused. Check the candidate folds exactly the mixed
        // layers' 3 matmuls + 2 qk_norm + 2 rope + 1 store node:
        //   matmuls 155 -> 113, qk_norm/rope 28 -> 0, store 14 -> 0,
        //   FusedQkvNorm 14 -> 28, QKV-region nodes -7 per mixed layer.
        let baseline_matmuls = 4 * (n_layer - expected_mixed) + 7 * expected_mixed + 1;
        let baseline_qk = 2 * expected_mixed;
        let baseline_rope = 2 * expected_mixed;
        let baseline_store = expected_mixed;
        let baseline_fused = n_layer - expected_mixed;
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::MatMul { .. })) + 3 * expected_mixed,
            baseline_matmuls,
            "[{tag}] candidate folds exactly the 3 QKV matmuls per mixed layer from master"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::QkNorm { .. })) + 2 * expected_mixed,
            baseline_qk,
            "[{tag}] candidate removes exactly the 2 qk_norm nodes per mixed layer"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::RoPE { .. })) + 2 * expected_mixed,
            baseline_rope,
            "[{tag}] candidate removes exactly the 2 rope nodes per mixed layer"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::KvcacheStore { .. })) + expected_mixed,
            baseline_store,
            "[{tag}] candidate removes exactly the KV store node per mixed layer"
        );
        assert_eq!(
            op_count(&fg, &|op| matches!(op, Op::FusedQkvNorm { .. })) - expected_mixed,
            baseline_fused,
            "[{tag}] candidate adds one mixed FusedQkvNorm per mixed layer on top of master's \
             concat-fused homogeneous layers"
        );
        assert_eq!(
            fg.nodes.len() + 7 * expected_mixed,
            ug.nodes.len() - 7 * (n_layer - expected_mixed),
            "[{tag}] candidate node count + 7 per mixed layer equals the master baseline \
             (unfused graph minus the 7 nodes each concat layer already folds)"
        );

        // A packed q8_0 KV cache must fall back to the unfused chain for the mixed
        // layers (#1109 has no packed epilogue arm); the concat class keeps its
        // packed-capable homogeneous fusion (#144).
        let pg = Qwen3Graph::build(
            q3,
            &GraphParams {
                cparams: CParams {
                    kv_format: KvFormat::Q8_0,
                    ..cparams
                },
                ..params.clone()
            },
        );
        assert_eq!(
            op_count(&pg, &|op| matches!(op, Op::FusedQkvNorm { .. })),
            n_layer - expected_mixed,
            "[{tag}] packed Q8_0 KV: only the concat-fused homogeneous layers keep \
             FusedQkvNorm; the mixed layers must fall back"
        );
        assert_eq!(
            pg.nodes
                .iter()
                .filter(|n| matches!(
                    (&n.op, &n.meta),
                    (Op::FusedQkvNorm { .. }, NodeMeta::FusedQkvNorm(m))
                        if matches!(&m.weights, FusedQkvNormWeights::Mixed { .. })
                ))
                .count(),
            0,
            "[{tag}] a packed Q8_0 KV cache must never build a mixed FusedQkvNorm"
        );
        assert_eq!(
            op_count(&pg, &|op| matches!(op, Op::QkNorm { .. })),
            2 * expected_mixed,
            "[{tag}] packed fallback runs both qk_norm nodes on each mixed layer"
        );
        assert_eq!(
            qkv_spine_launches(&pg, concat_launches, mixed_launches),
            master_expected,
            "[{tag}] packed fallback: concat layers stay fused, mixed layers run unfused"
        );

        // ── numeric A/B: default (mixed + concat fused) vs `fuse_qkv: false` ──
        // Fused arm: prefill + a short greedy decode sequence. Both arms feed
        // the same token at each step, so bit-identical logits imply the same
        // greedy sequence (every step's argmax is checked as well).
        let mut a = GraphCache::new();
        let pa = Qwen3Graph::forward_cached(q3, &ids, &positions, 1, n_ctx, &mut a);
        let mut a_logits = vec![pa];
        let mut a_tokens = Vec::with_capacity(n_decode);
        let mut next = argmax(a_logits.last().unwrap());
        for step in 0..n_decode {
            let l = Qwen3Graph::forward_cached(q3, &[next], &[nt + step], 1, n_ctx, &mut a);
            a_tokens.push(next);
            a_logits.push(l);
            next = argmax(a_logits.last().unwrap());
        }
        {
            let (g, _) = a.current().unwrap();
            let mut n_mixed = 0usize;
            let mut n_concat = 0usize;
            for n in &g.nodes {
                if let (Op::FusedQkvNorm { .. }, NodeMeta::FusedQkvNorm(m)) = (&n.op, &n.meta) {
                    match &m.weights {
                        FusedQkvNormWeights::Mixed { .. } => n_mixed += 1,
                        FusedQkvNormWeights::Concat { .. } => n_concat += 1,
                    }
                }
            }
            assert_eq!(
                (n_mixed, n_concat),
                (expected_mixed, n_layer - expected_mixed),
                "[{tag}] the default decode graph must fuse every layer: mixed for the \
                 mixed-quant triples, concat for the homogeneous ones"
            );
        }
        let mut b = GraphCache::new();
        let b_logits: Vec<Vec<f32>> = crate::config::with_config(
            crate::config::EngineConfig {
                fuse_qkv: false,
                ..Default::default()
            },
            || {
                let pb = Qwen3Graph::forward_cached(q3, &ids, &positions, 1, n_ctx, &mut b);
                let mut out = vec![pb];
                for (step, tok) in a_tokens.iter().enumerate() {
                    out.push(Qwen3Graph::forward_cached(
                        q3,
                        &[*tok],
                        &[nt + step],
                        1,
                        n_ctx,
                        &mut b,
                    ));
                }
                out
            },
        );
        {
            let (g, _) = b.current().unwrap();
            assert!(
                !g.nodes
                    .iter()
                    .any(|n| matches!(n.op, Op::FusedQkvNorm { .. })),
                "[{tag}] the fuse_qkv=false decode graph must be the unfused chain"
            );
        }

        // Prefill never fuses (nt > 1): both graphs run the same nodes and must
        // be bit-identical; the decode steps then pin the fused mixed arm.
        assert_eq!(a_logits.len(), b_logits.len());
        let mut maxd = 0.0f32;
        for (step, (la, lb)) in a_logits.iter().zip(&b_logits).enumerate() {
            let what = if step == 0 {
                "prefill".to_string()
            } else {
                format!("decode step {}", step - 1)
            };
            assert_eq!(la.len(), lb.len(), "[{tag}] {what}: logits length mismatch");
            let d = la
                .iter()
                .zip(lb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            maxd = maxd.max(d);
            assert_eq!(
                argmax(la),
                argmax(lb),
                "[{tag}] {what}: fused vs unfused greedy token differs"
            );
            assert_eq!(
                la, lb,
                "[{tag}] {what}: fused vs unfused logits must be bit-identical on CUDA \
                 (max |Δ| {d:.3e})"
            );
        }
        eprintln!("[#1109 {tag}] prefill + {n_decode} greedy decode steps: max |Δ| = {maxd:.3e}");

        // ── KV bytes: every layer's written K/V cell payloads, bitwise ──
        // A non-packed cell is contiguous from the region base: nkt f32 words for
        // f32, nkt/2 for f16 (the stores address halves at cell*nkt + j).
        let cell_words = if tag == "f16" { nkt / 2 } else { nkt };
        let mut kv_a = Vec::with_capacity(n_layer);
        for layer in 0..n_layer {
            let (_, alloc) = a.current().expect("fused cache current");
            let (k, v) = alloc.copy_kv_to_cpu(layer).expect("fused KV readback");
            kv_a.push((
                kv_payload_bits(&k, n_written, cell_words),
                kv_payload_bits(&v, n_written, cell_words),
            ));
        }
        let mut kv_b = Vec::with_capacity(n_layer);
        for layer in 0..n_layer {
            let (_, alloc) = b.current().expect("unfused cache current");
            let (k, v) = alloc.copy_kv_to_cpu(layer).expect("unfused KV readback");
            kv_b.push((
                kv_payload_bits(&k, n_written, cell_words),
                kv_payload_bits(&v, n_written, cell_words),
            ));
        }
        for layer in 0..n_layer {
            for (what, xa, xb) in [
                ("K", &kv_a[layer].0, &kv_b[layer].0),
                ("V", &kv_a[layer].1, &kv_b[layer].1),
            ] {
                assert_eq!(xa.len(), xb.len(), "[{tag}] layer {layer} {what} length");
                if let Some(i) = xa.iter().zip(xb.iter()).position(|(x, y)| x != y) {
                    panic!(
                        "[{tag}] layer {layer} {what} KV differs at payload word {i} \
                         (cell {}, elem {}): fused=0x{:08x} unfused=0x{:08x}",
                        i / cell_words,
                        i % cell_words,
                        xa[i],
                        xb[i]
                    );
                }
            }
        }
        assert!(
            kv_a.iter().any(|(k, v)| k.iter().chain(v).any(|w| *w != 0)),
            "[{tag}] the compared KV payload is all zero; the comparison would be vacuous"
        );
        eprintln!(
            "[#1109 {tag}] prefill+decode logits and all {n_layer} layers' K/V cell payloads \
             are bit-identical; {expected_mixed} mixed + {} concat layers; qkv launches: \
             candidate {} vs fuse_qkv=false {} (saved {}), vs master-est {} (incremental {})",
            n_layer - expected_mixed,
            qkv_spine_launches(&fg, concat_launches, mixed_launches),
            qkv_spine_launches(&ug, concat_launches, mixed_launches),
            saved,
            master_expected,
            incremental
        );
    }
}
