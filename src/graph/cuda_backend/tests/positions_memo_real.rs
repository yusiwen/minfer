//! #1142 — the positions/cells i32 memo must be numerically invisible on the
//! real Qwen3-0.6B decode graph.
//!
//! Two `GraphCache`s on the same engine run the same prefill and greedy decode:
//! one keeps the per-input memo on, the other disables memo hits after prefill
//! (`set_pos_memo_enabled_for_test(false)`), so the second re-converts on every
//! `positions_i32` request. Every decode step's logits and all 28 layers'
//! written K/V cell payloads must be bit-identical between the two arms, on
//! Qwen3-0.6B Q8_0 and Q4_K_M with f16 KV (the CUDA default and the README
//! bench cell).
//!
//! The decode steps also exercise invalidation: each step feeds a new position
//! through the same input buffer ids (and crosses the graph's CPU-input split
//! boundaries, which clear the memo). A stale memo hit would make the memo-on
//! arm read an earlier step's positions, and the exact logits would differ from
//! the memo-off arm. The memo-off arm's conversion count must exceed the
//! memo-on arm's, so the test cannot pass by silently disabling the memo.

use super::*;
use crate::graph::kvformat::KvFormat;
use crate::models::qwen3::graph::Qwen3Graph;
use crate::models::qwen3::Qwen3Model;
use crate::models::{Device, ModelDef};

/// Raw f32-word bits of the first `n_written` KV cells of one region. On the
/// CUDA backend an f16 cell occupies `nkt / 2` f32 words; words past the
/// written cells were never written and are not compared.
fn kv_payload_bits(region: &[f32], n_written: usize, cell_words: usize) -> Vec<u32> {
    let n = n_written * cell_words;
    assert!(
        region.len() >= n,
        "KV region has {} words, need {n} for {n_written} cells of {cell_words} words",
        region.len()
    );
    region[..n].iter().map(|x| x.to_bits()).collect()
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

fn cached_qwen3_path(file: &str) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    let mut p = std::path::PathBuf::from(home);
    p.push(".cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF");
    p.push(file);
    p.exists().then_some(p)
}

/// #1142: memo-on vs memo-off logits and all 28 layers' K/V cell payloads are
/// bit-identical on Qwen3-0.6B Q8_0 and Q4_K_M decode (f16 KV).
#[test]
fn cuda_positions_memo_matches_memo_off_on_qwen3_decode() {
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();

    let cases: [(&str, Option<std::path::PathBuf>, usize); 2] = [
        ("q8_0", cached_qwen3_path("Qwen3-0.6B-Q8_0.gguf"), 4usize),
        (
            "q4_k_m",
            cached_qwen3_path("qwen3-0.6b-q4_k_m.gguf"),
            8usize,
        ),
    ];
    let mut ran = 0usize;
    for (tag, path, n_decode) in cases {
        let Some(path) = path else {
            eprintln!("Qwen3-0.6B {tag} not cached; skipping the #1142 memo differential");
            continue;
        };
        ran += 1;
        let gguf = crate::gguf::load_gguf_model(&path).expect("parse GGUF");
        let tok = crate::tokenizer::Tokenizer::load(&gguf.parts[0].ctx).expect("tokenizer load");
        let ids = tok.encode("The capital of France is");
        assert!(!ids.is_empty());
        let nt = ids.len();
        let positions: Vec<usize> = (0..nt).collect();
        let n_ctx = nt + n_decode + 8;
        let n_written = nt + n_decode;

        let model = crate::models::load_model_configured(
            &gguf,
            "",
            crate::graph::offload::OffloadRequest::Default,
            Some("f16"),
        )
        .expect("load a #1142 memo gate engine");
        assert_eq!(
            model.device(),
            Device::Cuda,
            "[{tag}] the #1142 gate needs the CUDA path"
        );
        let q3: &Qwen3Model = model
            .as_any()
            .downcast_ref::<Qwen3Model>()
            .expect("qwen3 model");
        assert_eq!(
            q3.kv_format,
            KvFormat::F16,
            "[{tag}] this differential runs the f16 KV configuration"
        );
        let n_layer = q3.layers.len();
        let nkt = q3.hparams.n_kv_embd as usize;
        let cell_words = nkt / 2;

        let mut memo_on = GraphCache::new();
        let mut memo_off = GraphCache::new();
        let prefill_on = Qwen3Graph::forward_cached(q3, &ids, &positions, 1, n_ctx, &mut memo_on);
        let prefill_off = Qwen3Graph::forward_cached(q3, &ids, &positions, 1, n_ctx, &mut memo_off);
        assert_eq!(
            prefill_on, prefill_off,
            "[{tag}] prefill logits differ between the two engines"
        );

        // From here on the second engine converts every request; the first
        // keeps the memo. The same greedy token stream drives both.
        {
            let (_, alloc_off) = memo_off.current().expect("memo-off allocator");
            alloc_off
                .cuda_mut()
                .expect("CUDA backend")
                .set_pos_memo_enabled_for_test(false);
        }
        let mut logits_on = vec![prefill_on];
        let mut next = argmax(logits_on.last().unwrap());
        for step in 0..n_decode {
            let pos = nt + step;
            let lo = Qwen3Graph::forward_cached(q3, &[next], &[pos], 1, n_ctx, &mut memo_on);
            let lb = Qwen3Graph::forward_cached(q3, &[next], &[pos], 1, n_ctx, &mut memo_off);
            assert_eq!(
                argmax(&lo),
                argmax(&lb),
                "[{tag}] decode step {step}: greedy token differs with the memo on/off"
            );
            assert_eq!(
                lo, lb,
                "[{tag}] decode step {step}: memo-on logits must be bit-identical to memo-off"
            );
            logits_on.push(lo);
            next = argmax(logits_on.last().unwrap());
        }

        let (_, alloc_on) = memo_on.current().expect("memo-on allocator");
        let (_, alloc_off) = memo_off.current().expect("memo-off allocator");
        let on_conversions = alloc_on
            .cuda_mut()
            .expect("CUDA backend")
            .pos_conversion_count_for_test();
        let off_conversions = alloc_off
            .cuda_mut()
            .expect("CUDA backend")
            .pos_conversion_count_for_test();
        assert!(
            off_conversions > on_conversions,
            "[{tag}] memo-off must issue more positions_i32 conversions than memo-on \
             (on {on_conversions}, off {off_conversions}); equality would mean the memo \
             was silently inactive or the differential was vacuous"
        );

        let mut any_nonzero = false;
        for layer in 0..n_layer {
            let (ka, va) = alloc_on.copy_kv_to_cpu(layer).expect("memo-on KV readback");
            let (kb, vb) = alloc_off
                .copy_kv_to_cpu(layer)
                .expect("memo-off KV readback");
            let ka = kv_payload_bits(&ka, n_written, cell_words);
            let kb = kv_payload_bits(&kb, n_written, cell_words);
            let va = kv_payload_bits(&va, n_written, cell_words);
            let vb = kv_payload_bits(&vb, n_written, cell_words);
            any_nonzero |= ka.iter().chain(va.iter()).any(|w| *w != 0);
            assert_eq!(
                ka, kb,
                "[{tag}] layer {layer} K payload bits differ with the memo on/off"
            );
            assert_eq!(
                va, vb,
                "[{tag}] layer {layer} V payload bits differ with the memo on/off"
            );
        }
        assert!(
            any_nonzero,
            "[{tag}] the compared KV payload is all zero; the comparison would be vacuous"
        );
        eprintln!(
            "[#1142 {tag}] prefill + {n_decode} decode steps: memo-on vs memo-off logits and \
             all {n_layer} layers' K/V cell payloads bit-identical; positions_i32 conversions \
             on {on_conversions} vs off {off_conversions}"
        );
    }
    if ran == 0 {
        eprintln!("no Qwen3-0.6B file cached; the #1142 memo differential was skipped");
    }
}
