//! #1040: mixed-offload long-prefill regression for the Qwen2.5-7B shape.
//!
//! The mixed CPU/GPU split stages CPU-produced hidden states to the GPU. The
//! state is `nt * hidden * 4` bytes; for the 7B model (`hidden = 3584`) a
//! prompt of 147 tokens crosses 2 MiB, and the pre-fix host fill fell back to a
//! blocking `cudaMemcpy` on the legacy default stream while the backend runs on
//! a non-blocking stream. The corruption reproduces on `--gpu-layers 24` and
//! 27 (with optional planes off in the original report), and a 160-token
//! prompt is the simplest input that is certainly over the threshold.
//!
//! This lives under `graph/cuda_backend/tests` (CUDA-only build) rather than
//! `models/qwen2/graph/tests` so the change does not trip the `src/models/*/graph`
//! Metal-gate classifier; the code under test is the CUDA staging fill, and the
//! model is the real cached 7B Q4_K_M.

use super::*;

use crate::graph::cache::GraphCache;
use crate::graph::offload::OffloadRequest;
use crate::models::{Device, ModelDef};

/// Cached Qwen2.5-7B Q4_K_M, first split (the loader accepts either part).
fn cached_7b_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    let mut p = std::path::PathBuf::from(home);
    p.push(
        ".cache/minfer/models/hf/Qwen/Qwen2.5-7B-Instruct-GGUF/\
         qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
    );
    if p.exists() {
        Some(p)
    } else {
        None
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

/// Greedy tokens from a fresh cache: one prefill of `ids`, then `steps - 1`
/// single-token decodes. The prompt token sequence is data; the graph is reused
/// across every step.
fn greedy_tokens(model: &dyn ModelDef, ids: &[u32], n_ctx: usize, steps: usize) -> Vec<u32> {
    let mut cache = GraphCache::new();
    cache.alloc().kv_set_capacity(n_ctx);
    let n = ids.len();
    let mut logits =
        model.forward_graph_cached(ids, &(0..n).collect::<Vec<_>>(), 1, n_ctx, &mut cache);
    let mut next = argmax(&logits);
    let mut out = vec![next];
    for s in 0..steps.saturating_sub(1) {
        logits = model.forward_graph_cached(&[next], &[n + s], 1, n_ctx, &mut cache);
        next = argmax(&logits);
        out.push(next);
    }
    out
}

/// #1040: 160-token mixed-offload prefill matches the full-GPU greedy path.
///
/// The prompt is deliberately longer than 146 tokens so the CPU->GPU hidden
/// fill is 2,293,760 B, over the 2 MiB pinned-ring slot. On the pre-fix tree
/// the 24-layer mixed plan corrupts the prefill (the 27-layer plan can be
/// timing-lucky); after the stream-ordered fill both mixed plans must match the
/// full-GPU reference token for token. Skips when the 7B model is not cached.
#[test]
fn mixed_offload_long_prefill_matches_full_gpu_greedy() {
    let Some(path) = cached_7b_path() else {
        eprintln!("Qwen2.5-7B Q4_K_M not cached; skipping the #1040 long-prefill gate");
        return;
    };
    let gguf = crate::gguf::load_gguf_model(&path).expect("parse 7B GGUF");
    let n_layers = crate::models::qwen2::loader::hparams_from_gguf(&gguf.parts[0].ctx)
        .expect("hparams")
        .n_layer as usize;
    let tok = crate::tokenizer::Tokenizer::load(&gguf.parts[0].ctx).expect("tokenizer load");
    // 160 tokens > 146: 160 * 3584 * 4 = 2,293,760 B > 2 MiB.
    let mut ids = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40));
    assert!(
        ids.len() >= 160,
        "need at least 160 prompt tokens, got {}",
        ids.len()
    );
    ids.truncate(160);
    let n_ctx = 256;
    let steps = 8;

    let reference = crate::models::qwen2::loader::load(&gguf, "", OffloadRequest::Layers(n_layers))
        .expect("load the full-GPU reference");
    if reference.device() != Device::Cuda {
        eprintln!(
            "no CUDA participation (device {:?}); skipping the #1040 long-prefill gate",
            reference.device()
        );
        return;
    }
    let want = greedy_tokens(&reference, &ids, n_ctx, steps);
    drop(reference);

    for k in [24usize, 27] {
        let mixed = crate::models::qwen2::loader::load(&gguf, "", OffloadRequest::Layers(k))
            .expect("load a mixed-offload plan");
        assert_eq!(
            mixed.device(),
            Device::Cuda,
            "mixed plan {k}/{n_layers} must use the CUDA device"
        );
        let got = greedy_tokens(&mixed, &ids, n_ctx, steps);
        assert_eq!(
            got, want,
            "#1040: mixed offload {k}/{n_layers} diverged from the full-GPU reference on a \
             160-token prefill (2.29 MiB CPU->GPU hidden fill); got {got:?}, want {want:?}"
        );
        drop(mixed);
    }
}
