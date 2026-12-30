//! Attention parity: FA prefill, split decode and cross-sequence isolation.
//!
//! Split out of `src/graph/cuda_backend/tests.rs` (issue #267): a pure move, so
//! the fixtures live in the parent module and are reached through `use super::*;`.

use super::*;

/// E1b: the CUDA windowed instantiations must give each sequence its own
/// window, matching `cpu_backend`'s `two_sequences_do_not_cross_attend`.
/// Device-gated — CI has no GPU, so it compiles there and runs where one
/// exists (on dgxspark it passes on GB10/sm_121; the original `hd = 2`
/// fixture could not have, see the E1b record).
#[test]
fn cuda_two_sequences_do_not_cross_attend() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    cb.set_kv_f16_for_test(false); // f32 KV keeps the store and the attention in one dtype

    // One head, hd = 4, two sequences: sequence 0 owns row 0, sequence 1
    // owns row 2. The values make a leak change the answer — query 1 scores
    // 1.0 against sequence 0's key, so a window starting at 0 would blend
    // V(0) into the result instead of returning V(2).
    //
    // hd must be a multiple of 4: the CUDA attention kernels reject anything
    // else (`attention head dim ... outside the kernel's supported range`),
    // so the original hd = 2 fixture could never execute on a device — the
    // test compiled and skipped everywhere until dgxspark got a working GPU.
    let (nh, nk, hd, nt, n_ctx) = (1usize, 1usize, 4usize, 2usize, 4usize);
    let nkt = nk * hd;
    let mut gb = GraphBuilder::new();
    gb.set_explicit_span(true);
    let pos = gb.input("positions", [nt, 1, 1, 1], DType::I32);
    let q = gb.input("q", [nh * hd, nt, 1, 1], DType::F32);
    let k = gb.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = gb.input("v", [nkt, nt, 1, 1], DType::F32);
    let st = gb.kvcache_store(0, k, v, n_ctx);
    let kv = gb.kvcache_load(0, nkt, n_ctx, nk);
    let at = gb.attn(
        q,
        kv,
        pos,
        crate::graph::ops::AttnMode::Gqa,
        crate::graph::ops::AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk,
            hd,
            hd_kv: hd,
            nkt,
            scale: 1.0,
        },
    );
    gb.output(at);
    let g = gb.build();
    assert!(
        g.nodes.iter().any(|n| matches!(
            n.op,
            crate::graph::ops::Op::Attn {
                explicit_span: true,
                ..
            }
        )),
        "the attention node must declare explicit_span"
    );

    let i32bits = |v: &[u32]| -> Vec<f32> { v.iter().map(|&x| f32::from_bits(x)).collect() };
    let kreg = cb.alloc_buffer(n_ctx * nkt);
    let vreg = cb.alloc_buffer(n_ctx * nkt);
    let kb = cb.alloc_buffer(nkt * nt);
    let vb = cb.alloc_buffer(nkt * nt);
    let qb = cb.alloc_buffer(nh * hd * nt);
    let pb = cb.alloc_buffer(nt);
    let sb = cb.alloc_buffer(2 * nt);
    let ob = cb.alloc_buffer(nh * hd * nt);
    // token 0 = [1,0,0,0] (sequence 0), token 1 = [1,0,0,0] (sequence 1)
    cb.write_host(qb, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        .unwrap();
    // row 0 = k [1,0,0,0] / v [1,0,0,0]; row 2 = k [0,1,0,0] / v [0,1,0,0]
    cb.write_host(kb, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        .unwrap();
    cb.write_host(vb, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        .unwrap();
    cb.write_host(pb, &i32bits(&[0, 2])).unwrap();
    cb.write_host(sb, &i32bits(&[0, 2, 1, 3])).unwrap(); // lo block, hi block

    cb.exec_ids(&g.nodes[st], &[kb, vb, pb], kreg, Some((kreg, vreg)))
        .unwrap();
    cb.exec_ids(&g.nodes[at], &[qb, kreg, pb, sb], ob, Some((kreg, vreg)))
        .unwrap();
    // `copy_to_host`, not the trait's `read_host`: CUDA cannot return a
    // borrowed slice of device memory, so its `read_host` is `None` by
    // design (alloc.rs's `copy_to_cpu` CUDA arm does the same copy).
    let got = cb.copy_to_host(ob).unwrap();
    assert!(
        (got[0] - 1.0).abs() < 1e-4
            && got[1].abs() < 1e-4
            && got[2].abs() < 1e-4
            && got[3].abs() < 1e-4,
        "token 0 must attend to its own row: {got:?}"
    );
    assert!(
        got[4].abs() < 1e-4
            && (got[5] - 1.0).abs() < 1e-4
            && got[6].abs() < 1e-4
            && got[7].abs() < 1e-4,
        "token 1 saw the other sequence: {got:?}"
    );
}
#[test]
fn cuda_fa_prefill_attention_parity() {
    // #845: both head dims the FA prefill is instantiated for, each against the
    // CPU reference — 128 was the only shape this gate covered while the
    // dispatch admitted hd 128 alone.
    // #1037: the hd-128 route assertion is gated on the queried opt-in
    // shared-memory limit; the hd-128 parity check still runs on the fallback.
    for hd in [64usize, 128usize] {
        fa_prefill_f16_parity(hd);
    }
}

/// One head dim of [`cuda_fa_prefill_attention_parity`]'s loop. `hd` is a
/// template shape on the kernel side, so a regression at either shape is this
/// gate's to catch.
///
/// #1037: when the queried `cudaDevAttrMaxSharedMemoryPerBlockOptin` is below
/// the hd-128 FA need (`FA_PREFILL_HD128_SMEM_NEED`), the hd-128 arm's parity
/// assertion still runs on the legacy fallback, but the "FA launch ran" route
/// assertion is skipped with the device fact (and the fallback is required to
/// leave the FA counter at zero).
fn fa_prefill_f16_parity(hd: usize) {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let smem_limit = cb.state.optin_smem_limit();
    let hd128_fa = smem_limit >= crate::cuda::FA_PREFILL_HD128_SMEM_NEED;
    cb.set_kv_f16_for_test(true);
    let (nh, nk_h) = (4usize, 2usize);
    let nkt = nk_h * hd;
    let (nt, n_ctx) = (100usize, 128usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let pos: Vec<usize> = (0..nt).collect();

    let mut b = GraphBuilder::new();
    let q = b.input("q", [nh * hd, nt, 1, 1], DType::F32);
    let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
    let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let _store = b.kvcache_store(0, k, v, n_ctx);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    b.output(at);
    let g = b.build();

    let (xb_q, xb_k, xb_v) = (
        cb.alloc_buffer(nh * hd * nt),
        cb.alloc_buffer(nkt * nt),
        cb.alloc_buffer(nkt * nt),
    );
    let xb_p = cb.alloc_buffer(nt);
    let ob_at = cb.alloc_buffer(nh * hd * nt);
    let (kreg, vreg) = (cb.alloc_buffer(nkt * n_ctx), cb.alloc_buffer(nkt * n_ctx));

    // #845: the route arm. A 5e-3 CPU comparison alone would pass on the legacy
    // per-(token,head) kernel too, so the chokepoint's counter has to prove the
    // FA prefill actually ran at this head dim.
    crate::testfail::reset_checked();
    let qs: Vec<f32> = (0..nh * hd * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pb: Vec<f32> = pos.iter().map(|&p| f32::from_bits(p as u32)).collect();
    let to_half =
        |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect() };
    let ks_h = to_half(&ks);
    let vs_h = to_half(&vs);
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(xb_k, &ks).unwrap();
    cb.write_host(xb_v, &vs).unwrap();
    cb.write_host(xb_p, &pb).unwrap();
    cb.write_host(kreg, &vec![0f32; nkt * n_ctx]).unwrap();
    cb.write_host(vreg, &vec![0f32; nkt * n_ctx]).unwrap();

    cb.exec_ids(
        &g.nodes[_store],
        &[xb_k, xb_v, xb_p],
        kreg,
        Some((kreg, vreg)),
    )
    .unwrap();
    cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
        .unwrap();

    let mut kfull = vec![0f32; nkt * n_ctx];
    let mut vfull = vec![0f32; nkt * n_ctx];
    for (t, &p) in pos.iter().enumerate() {
        kfull[p * nkt..(p + 1) * nkt].copy_from_slice(&ks_h[t * nkt..(t + 1) * nkt]);
        vfull[p * nkt..(p + 1) * nkt].copy_from_slice(&vs_h[t * nkt..(t + 1) * nkt]);
    }
    let span = crate::graph::cpu_backend::causal_span(&pos);
    let mut aref = vec![0f32; nh * hd * nt];
    crate::graph::cpu_backend::cpu_gqa_attn(
        &qs, &kfull, &vfull, &span, nt, nh, nk_h, hd, hd, nkt, &mut aref, scale,
    )
    .unwrap();
    let agot = cb.copy_to_host(ob_at).unwrap();
    let mut maxe = 0f32;
    for (a, r) in agot.iter().zip(aref.iter()) {
        maxe = maxe.max((a - r).abs());
    }
    println!("fa prefill attention: max err {maxe:.6} (hd {hd})");
    assert_close("fa_prefill_kv", &agot, &aref, 5e-3);
    if hd == 128 && !hd128_fa {
        let fa = crate::testfail::checked("cuda_fa_prefill_f16");
        eprintln!(
            "skipping the hd-128 FA route assertion: the hd-128 FA prefill needs {} B of \
             opt-in shared memory (`attention_prefill.cu`), but this device's queried \
             cudaDevAttrMaxSharedMemoryPerBlockOptin is {smem_limit} B, so the parity check \
             above ran on the legacy fallback (cuda_fa_prefill_f16={fa})",
            crate::cuda::FA_PREFILL_HD128_SMEM_NEED
        );
        assert_eq!(
            fa, 0,
            "a device below the hd-128 FA shared-memory need must take the legacy fallback; \
             the FA counter moving here would mean the device-fact gate misjudged it"
        );
        return;
    }
    assert!(
        crate::testfail::checked("cuda_fa_prefill_f16") > 0,
        "the f16 prefill at hd {hd} did not reach the FA launch (it fell back to the legacy \
         kernel); this gate would otherwise pass on the old route"
    );
}

/// #1037: the hd-128 q8_0 attention-output fusion needs both the production
/// q8_0 panel route (`mmq_active` and the panel/fusion gates) and a launchable
/// hd-128 FA prefill. Returns the concrete device fact when either is missing,
/// so each fusion gate skips instead of failing on a capability it does not
/// have; `None` means the real assertions must run.
fn hd128_q80_fusion_missing(cb: &CudaBackend) -> Option<String> {
    let limit = cb.state.optin_smem_limit();
    let panel_route = cb.state.mmq_q80_swz_fusion_enabled();
    let hd128_fa = limit >= crate::cuda::FA_PREFILL_HD128_SMEM_NEED;
    if panel_route && hd128_fa {
        return None;
    }
    let cc = cb.state.cc();
    Some(format!(
        "hd-128 q8_0 attention-output fusion needs the q8_0 panel route and an hd-128 FA \
         prefill: mmq_active={}, q8_panel_fusion={}, sm={}.{} (cc={cc}), \
         cudaDevAttrMaxSharedMemoryPerBlockOptin={limit} B (the hd-128 FA need is {} B, \
         `attention_prefill.cu`)",
        cb.state.mmq_active(),
        panel_route,
        cc / 100,
        cc % 100,
        crate::cuda::FA_PREFILL_HD128_SMEM_NEED,
    ))
}

#[test]
fn cuda_q80_attention_output_fuses_into_the_prefill() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if let Some(why) = hd128_q80_fusion_missing(&cb) {
        eprintln!("skipping: {why}");
        return;
    }
    cb.set_kv_f16_for_test(true);
    let (nh, nk_h, hd) = (4usize, 2usize, 128usize);
    let nkt = nk_h * hd;
    let (nt, n_ctx) = (200usize, 256usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let pos: Vec<usize> = (0..nt).collect();

    let mut b = GraphBuilder::new();
    let q = b.input("q", [nh * hd, nt, 1, 1], DType::F32);
    let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
    let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, n_ctx);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    let mut w = Tensor::new(TensorType::Q8_0, &[(nh * hd) as i64, 32, 1, 1]);
    w.name = "attn_wo_q8".to_string();
    let m = b.matmul(at, &w, None);
    b.output(m);
    let g = b.build();
    assert!(
        g.fused_a_is_q80_only(at),
        "the attention output's only consumer is a q8_0 MatMul"
    );
    cb.set_fused_a_map(&g);
    assert!(
        cb.fused_a_q80_ok(at),
        "set_fused_a_map must carry the attention node"
    );

    let (xb_q, xb_k, xb_v) = (
        cb.alloc_buffer(nh * hd * nt),
        cb.alloc_buffer(nkt * nt),
        cb.alloc_buffer(nkt * nt),
    );
    let xb_p = cb.alloc_buffer(nt);
    let out = cb.alloc_buffer(nh * hd * nt);
    let (kreg, vreg) = (cb.alloc_buffer(nkt * n_ctx), cb.alloc_buffer(nkt * n_ctx));
    let qs: Vec<f32> = (0..nh * hd * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pb: Vec<f32> = pos.iter().map(|&p| f32::from_bits(p as u32)).collect();
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(xb_k, &ks).unwrap();
    cb.write_host(xb_v, &vs).unwrap();
    cb.write_host(xb_p, &pb).unwrap();
    cb.write_host(kreg, &vec![0f32; nkt * n_ctx]).unwrap();
    cb.write_host(vreg, &vec![0f32; nkt * n_ctx]).unwrap();

    crate::testfail::reset_checked();
    cb.exec_ids(
        &g.nodes[store],
        &[xb_k, xb_v, xb_p],
        kreg,
        Some((kreg, vreg)),
    )
    .unwrap();
    cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], out, Some((kreg, vreg)))
        .unwrap();
    assert!(
        crate::testfail::checked("cuda_attn_q80_fused") > 0,
        "an all-q8_0 consumer must take the fused attention q8 epilogue"
    );
    assert!(
        crate::testfail::checked("cuda_fa_prefill_f16") > 0,
        "the fused path must still land in the causal f16 FA instantiation"
    );
    cb.synchronize();
    let _ = out;
}

/// #1005: a packed causal KV prefill takes the once-per-layer f16 staging route
/// and still fuses the q8 output epilogue; the staged-route and fused counters
/// both have to move.
#[test]
fn cuda_q80_attention_output_fuses_with_packed_kv() {
    use crate::graph::kvformat::KvFormat;
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if let Some(why) = hd128_q80_fusion_missing(&cb) {
        eprintln!("skipping: {why}");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    cb.set_kv_q8_for_test();
    let (nh, nk_h, hd) = (4usize, 2usize, 128usize);
    let nkt = nk_h * hd;
    let (nt, n_ctx) = (200usize, 256usize);
    let row_words = KvFormat::Q8_0.row_elems(nkt);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let pos: Vec<usize> = (0..nt).collect();

    let mut b = GraphBuilder::new();
    b.set_kv_format(KvFormat::Q8_0);
    let q = b.input("q", [nh * hd, nt, 1, 1], DType::F32);
    let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
    let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, n_ctx);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    let mut w = Tensor::new(TensorType::Q8_0, &[(nh * hd) as i64, 32, 1, 1]);
    w.name = "attn_wo_q8_packed".to_string();
    let m = b.matmul(at, &w, None);
    b.output(m);
    let g = b.build();
    assert!(g.fused_a_is_q80_only(at));
    cb.set_fused_a_map(&g);
    assert!(cb.fused_a_q80_ok(at));

    let (xb_q, xb_k, xb_v) = (
        cb.alloc_buffer(nh * hd * nt),
        cb.alloc_buffer(nkt * nt),
        cb.alloc_buffer(nkt * nt),
    );
    let xb_p = cb.alloc_buffer(nt);
    let out = cb.alloc_buffer(nh * hd * nt);
    let (kreg, vreg) = (
        cb.alloc_buffer(n_ctx * row_words),
        cb.alloc_buffer(n_ctx * row_words),
    );
    let qs: Vec<f32> = (0..nh * hd * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pb: Vec<f32> = pos.iter().map(|&p| f32::from_bits(p as u32)).collect();
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(xb_k, &ks).unwrap();
    cb.write_host(xb_v, &vs).unwrap();
    cb.write_host(xb_p, &pb).unwrap();
    cb.write_host(kreg, &vec![0f32; n_ctx * row_words]).unwrap();
    cb.write_host(vreg, &vec![0f32; n_ctx * row_words]).unwrap();

    crate::testfail::reset_checked();
    cb.exec_ids(
        &g.nodes[store],
        &[xb_k, xb_v, xb_p],
        kreg,
        Some((kreg, vreg)),
    )
    .unwrap();
    cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], out, Some((kreg, vreg)))
        .unwrap();
    assert!(
        crate::testfail::checked("cuda_attn_q80_fused") > 0,
        "a packed causal prefill must fuse when the staged f16 route is taken"
    );
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged") > 0,
        "the packed causal prefill must take the once-per-layer f16 staging route"
    );
    cb.synchronize();
    let _ = out;
}

/// #1005: a short causal packed prefill stays on the per-tile Q8_0 route and
/// fuses there directly; the staging counter must not move.
#[test]
fn cuda_q80_attention_output_fuses_with_packed_kv_per_tile() {
    use crate::graph::kvformat::KvFormat;
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    if let Some(why) = hd128_q80_fusion_missing(&cb) {
        eprintln!("skipping: {why}");
        return;
    }
    let _guard = crate::cuda::CudaState::model_load_guard();
    cb.set_kv_q8_for_test();
    let (nh, nk_h, hd) = (4usize, 2usize, 128usize);
    let nkt = nk_h * hd;
    let (nt, n_ctx) = (64usize, 128usize);
    let row_words = KvFormat::Q8_0.row_elems(nkt);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let pos: Vec<usize> = (0..nt).collect();

    let mut b = GraphBuilder::new();
    b.set_kv_format(KvFormat::Q8_0);
    let q = b.input("q", [nh * hd, nt, 1, 1], DType::F32);
    let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
    let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, n_ctx);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    let mut w = Tensor::new(TensorType::Q8_0, &[(nh * hd) as i64, 32, 1, 1]);
    w.name = "attn_wo_q8_packed_direct".to_string();
    let m = b.matmul(at, &w, None);
    b.output(m);
    let g = b.build();
    assert!(g.fused_a_is_q80_only(at));
    cb.set_fused_a_map(&g);
    assert!(cb.fused_a_q80_ok(at));

    let (xb_q, xb_k, xb_v) = (
        cb.alloc_buffer(nh * hd * nt),
        cb.alloc_buffer(nkt * nt),
        cb.alloc_buffer(nkt * nt),
    );
    let xb_p = cb.alloc_buffer(nt);
    let out = cb.alloc_buffer(nh * hd * nt);
    let (kreg, vreg) = (
        cb.alloc_buffer(n_ctx * row_words),
        cb.alloc_buffer(n_ctx * row_words),
    );
    let qs: Vec<f32> = (0..nh * hd * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pb: Vec<f32> = pos.iter().map(|&p| f32::from_bits(p as u32)).collect();
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(xb_k, &ks).unwrap();
    cb.write_host(xb_v, &vs).unwrap();
    cb.write_host(xb_p, &pb).unwrap();
    cb.write_host(kreg, &vec![0f32; n_ctx * row_words]).unwrap();
    cb.write_host(vreg, &vec![0f32; n_ctx * row_words]).unwrap();

    crate::testfail::reset_checked();
    cb.exec_ids(
        &g.nodes[store],
        &[xb_k, xb_v, xb_p],
        kreg,
        Some((kreg, vreg)),
    )
    .unwrap();
    cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], out, Some((kreg, vreg)))
        .unwrap();
    assert!(
        crate::testfail::checked("cuda_attn_q80_fused") > 0,
        "a short packed causal prefill must fuse directly on the q8_0 layout"
    );
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged") == 0,
        "a single query tile must stay on the per-tile Q8_0 route"
    );
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0") > 0,
        "the direct packed fused path must name the Q8_0 FA instantiation"
    );
    cb.synchronize();
    let _ = out;
}

/// #144 item 3: FA prefill over a **packed** cache. Same shape and reference as
/// [`Self::cuda_fa_prefill_attention_parity`] — `nt = 100 > 16` at each head dim
/// the dispatch sends to the FA prefill (128 and, since #845, 64) — but the
/// cache is Q8_0, so
/// the staging dequantizes each packed cell into the f16 tile instead of
/// copying halves. The reference is the CPU attention over the **same packed
/// bytes** dequantized on the host, so the only difference is the f16 staging:
/// the class the f16 FA gate already pins.
///
/// The observation arm is what makes this a gate about the *packed FA route*
/// rather than about "some attention kernel": the parity arm alone would pass
/// if the launch silently fell back to the general layout-tagged kernel, so the
/// chokepoint's `testfail::note_checked` counter is asserted to have moved.
#[test]
fn cuda_q8_0_fa_prefill_attention_parity() {
    // #845: both head dims, same reason as the f16 twin above.
    // #1037: the hd-128 route/staged assertions are gated on the queried
    // opt-in shared-memory limit; the hd-128 parity check still runs on the
    // general layout-tagged fallback.
    for hd in [64usize, 128usize] {
        fa_prefill_q8_0_parity(hd);
    }
}

/// One head dim of [`cuda_q8_0_fa_prefill_attention_parity`]'s loop.
fn fa_prefill_q8_0_parity(hd: usize) {
    use crate::graph::kvformat::KvFormat;
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let smem_limit = cb.state.optin_smem_limit();
    let hd128_fa = smem_limit >= crate::cuda::FA_PREFILL_HD128_SMEM_NEED;
    let _guard = crate::cuda::CudaState::model_load_guard();
    cb.set_kv_q8_for_test();
    let (nh, nk_h) = (4usize, 2usize);
    let nkt = nk_h * hd;
    let row_words = KvFormat::Q8_0.row_elems(nkt);
    // #865: the tile is 128 query rows, so `nt` must exceed it for the staged
    // (once-per-layer) route to be the one under test — and 200 gives one full tile
    // plus one tail tile, i.e. both output-store paths.
    let (nt, n_ctx) = (200usize, 256usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let pos: Vec<usize> = (0..nt).collect();

    let mut b = GraphBuilder::new();
    b.set_kv_format(KvFormat::Q8_0);
    let q = b.input("q", [nh * hd, nt, 1, 1], DType::F32);
    let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
    let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
    let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
    let store = b.kvcache_store(0, k, v, n_ctx);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    b.output(at);
    let g = b.build();

    let (xb_q, xb_k, xb_v) = (
        cb.alloc_buffer(nh * hd * nt),
        cb.alloc_buffer(nkt * nt),
        cb.alloc_buffer(nkt * nt),
    );
    let xb_p = cb.alloc_buffer(nt);
    let ob_at = cb.alloc_buffer(nh * hd * nt);
    let (kreg, vreg) = (
        cb.alloc_buffer(n_ctx * row_words),
        cb.alloc_buffer(n_ctx * row_words),
    );

    let qs: Vec<f32> = (0..nh * hd * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pb: Vec<f32> = pos.iter().map(|&p| f32::from_bits(p as u32)).collect();
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(xb_k, &ks).unwrap();
    cb.write_host(xb_v, &vs).unwrap();
    cb.write_host(xb_p, &pb).unwrap();
    cb.write_host(kreg, &vec![0f32; n_ctx * row_words]).unwrap();
    cb.write_host(vreg, &vec![0f32; n_ctx * row_words]).unwrap();

    crate::testfail::reset_checked();
    cb.exec_ids(
        &g.nodes[store],
        &[xb_k, xb_v, xb_p],
        kreg,
        Some((kreg, vreg)),
    )
    .unwrap();
    cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
        .unwrap();

    // The reference reads the *same* packed bytes the device wrote (the store is
    // byte-exact against the CPU quantizer, its own gate), dequantized on the
    // host, so the only difference left is the f16 staging.
    let pk = cb.copy_to_host(kreg).unwrap();
    let pv = cb.copy_to_host(vreg).unwrap();
    let mut kfull = vec![0f32; nkt * n_ctx];
    let mut vfull = vec![0f32; nkt * n_ctx];
    for &p in &pos {
        crate::graph::kvformat::unpack_q8_0_cells(
            &pk,
            nkt,
            p,
            1,
            &mut kfull[p * nkt..(p + 1) * nkt],
        );
        crate::graph::kvformat::unpack_q8_0_cells(
            &pv,
            nkt,
            p,
            1,
            &mut vfull[p * nkt..(p + 1) * nkt],
        );
    }
    assert!(
        kfull.iter().any(|x| *x != 0.0),
        "the dequantized reference is all zero; the comparison would be vacuous"
    );
    let span = crate::graph::cpu_backend::causal_span(&pos);
    let mut aref = vec![0f32; nh * hd * nt];
    crate::graph::cpu_backend::cpu_gqa_attn(
        &qs, &kfull, &vfull, &span, nt, nh, nk_h, hd, hd, nkt, &mut aref, scale,
    )
    .unwrap();
    let agot = cb.copy_to_host(ob_at).unwrap();
    let mut maxe = 0f32;
    for (a, r) in agot.iter().zip(aref.iter()) {
        maxe = maxe.max((a - r).abs());
    }
    println!("q8_0 fa prefill attention: max err {maxe:.6}");
    assert_close("fa_prefill_q8kv", &agot, &aref, 5e-3);

    if hd == 128 && !hd128_fa {
        let fa = crate::testfail::checked("cuda_fa_prefill_q8_0");
        let staged = crate::testfail::checked("cuda_fa_prefill_q8_0_staged");
        eprintln!(
            "skipping the hd-128 packed FA route/staged assertions: the hd-128 FA prefill \
             needs {} B of opt-in shared memory (`attention_prefill.cu`), but this device's \
             queried cudaDevAttrMaxSharedMemoryPerBlockOptin is {smem_limit} B, so the \
             parity check above ran on the general layout-tagged fallback \
             (cuda_fa_prefill_q8_0={fa}, cuda_fa_prefill_q8_0_staged={staged})",
            crate::cuda::FA_PREFILL_HD128_SMEM_NEED
        );
        assert_eq!(
            fa, 0,
            "a device below the hd-128 FA shared-memory need must take the general fallback; \
             the packed FA counter moving here would mean the device-fact gate misjudged it"
        );
        assert_eq!(
            staged, 0,
            "a fallback packed prefill must not report the once-per-layer staging plane"
        );
        return;
    }

    // Observation arm: the dispatch must have taken the FA launch, not the
    // general layout-tagged fallback.
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0") > 0,
        "the packed prefill did not reach the FA launch (it fell back to the general \
         layout-tagged kernel); this gate would otherwise pass on the old route"
    );
    // #858: and the causal route must have taken the once-per-layer staging plane,
    // not the per-tile dequantizing repeat this ticket exists to remove.
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged") > 0,
        "the packed causal prefill did not take the once-per-layer staging plane (#858); \
         the per-tile packed FA route is still within this gate's 5e-3 tolerance, so only \
         this counter can tell the two apart"
    );

    // #858's numerics claim: the plane is a *work removal*, not a numerics change.
    // Re-run the same node with the per-tile repeat (`MINFER_NO_KV_STAGE=1`'s arm)
    // and require bit identity — the plane holds exactly the halves `kv8_q8_0`
    // would have written into the tile, so nothing downstream may move.
    let mut no_stage = crate::config::EngineConfig::default();
    no_stage.no_kv_stage = true;
    let staged_before = crate::testfail::checked("cuda_fa_prefill_q8_0_staged");
    crate::config::with_config(no_stage, || {
        cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
            .unwrap();
    });
    // The control arm must NOT have taken the plane, or the comparison is vacuous.
    assert_eq!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged"),
        staged_before,
        "the MINFER_NO_KV_STAGE control arm still took the staging plane; the bitwise \
         comparison below would compare the plane with itself"
    );
    let per_tile = cb.copy_to_host(ob_at).unwrap();
    let differ = agot
        .iter()
        .zip(&per_tile)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        differ,
        0,
        "the staged plane is not bit-identical to the per-tile repeat: {differ} of {} \
         elements differ (it must be a pure work removal)",
        agot.len()
    );

    // ── #862: the plane is window-bounded, not arena-bounded ─────────────────
    // Point the same node at a *bigger* region (1024 rows against this graph's
    // 128-row arena) so the asserted size can tell the two sizings apart: the hint
    // is `nt = 100`, which the backend rounds up to one `PLANE_ROW_BUCKET`, so the
    // plane must be `4 * 256 * nkt` bytes — 4x under the arena-sized one this gate
    // just measured and 16x under the region it is pointed at.
    let (kbig, vbig) = (
        cb.alloc_buffer(1024 * row_words),
        cb.alloc_buffer(1024 * row_words),
    );
    cb.write_host(kbig, &vec![0f32; 1024 * row_words]).unwrap();
    cb.write_host(vbig, &vec![0f32; 1024 * row_words]).unwrap();
    cb.exec_ids(
        &g.nodes[store],
        &[xb_k, xb_v, xb_p],
        kbig,
        Some((kbig, vbig)),
    )
    .unwrap();
    cb.reset_kv_stage_for_test();
    cb.note_plane_rows(nt);
    crate::testfail::reset_checked();
    cb.exec_ids(&g.nodes[at], &[xb_q, kbig, xb_p], ob_at, Some((kbig, vbig)))
        .unwrap();
    let hinted = cb.copy_to_host(ob_at).unwrap();
    assert_eq!(
        hinted.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        agot.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "the window-bounded plane changed the output"
    );
    assert!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged") > 0,
        "the hinted forward did not take the staging plane"
    );
    let rows = crate::graph::cuda_backend::plane_rows(1024, nt);
    assert_eq!(
        rows,
        crate::graph::cuda_backend::PLANE_ROW_BUCKET,
        "one bucket"
    );
    assert_eq!(
        cb.kv_stage_bytes_for_test(),
        4 * rows * nkt,
        "the plane must be sized by the window ({rows} rows), not by the 1024-row region"
    );

    // ── #862: the budget guard refuses the plane and falls back ──────────────
    // Armed, the refusal must be the per-tile route (bit-identical output), not an
    // error, and it must be observable at its chokepoint.
    cb.reset_kv_stage_for_test();
    crate::testfail::reset_checked();
    {
        let _g = crate::testfail::InjectionGuard::arm("cuda_kv_stage_budget");
        cb.exec_ids(&g.nodes[at], &[xb_q, kbig, xb_p], ob_at, Some((kbig, vbig)))
            .unwrap();
    }
    let refused = cb.copy_to_host(ob_at).unwrap();
    assert_eq!(
        refused.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        agot.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "the refused forward did not fall back to the per-tile route"
    );
    assert_eq!(
        crate::testfail::checked("cuda_fa_prefill_q8_0_staged"),
        0,
        "the refused forward still took a staging plane"
    );
    assert!(
        crate::testfail::checked("cuda_kv_stage_refused") > 0,
        "the refusal was not observable at its chokepoint"
    );
    assert_eq!(
        cb.kv_stage_bytes_for_test(),
        0,
        "a refused plane must not be allocated"
    );
}

/// #1202: the #862 window bound must reach the Attn node through the real
/// allocator path. `positions` is `I32`, so `assign_backends` puts it on the
/// CPU backend and the scheduler stages it to CUDA under a pool buffer id that
/// is not the positions node id; the old per-buffer lookup missed in every
/// rebuilt model graph, leaving the packed staging plane arena-sized. The
/// scalar `positions_rows` refreshed by `fill_input_i32` sizes the plane from
/// the window bucket.
#[test]
fn cuda_prefill_plane_rows_reaches_the_attn_node_through_the_allocator() {
    use crate::graph::kvformat::KvFormat;
    let _guard = crate::cuda::CudaState::model_load_guard();
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let (nh, nk_h, hd) = (4usize, 2usize, 64usize);
    let nkt = nk_h * hd;
    // `nt > FA_TQ` (128) so the packed causal prefill takes the once-per-layer
    // staging plane; the arena is 1024 rows, so a window-bucketed plane
    // (256 rows) is four times smaller than the arena-sized one.
    let (nt, n_ctx) = (200usize, 1024usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let sched = BackendScheduler::new();

    let qs: Vec<f32> = (0..nh * hd * nt)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let ks: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let vs: Vec<f32> = (0..nkt * nt)
        .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
        .collect();
    let pos_u32: Vec<u32> = (0..nt as u32).collect();
    let cells_u32: Vec<u32> = (0..nt as u32).collect();

    let setup = |graphs: bool| -> (crate::graph::ComputeGraph, GraphAllocator) {
        let mut b = GraphBuilder::new();
        b.set_kv_format(KvFormat::Q8_0);
        let q = b.input("q", [nh * hd, nt, 1, 1], DType::F32);
        let k = b.input("k", [nkt, nt, 1, 1], DType::F32);
        let v = b.input("v", [nkt, nt, 1, 1], DType::F32);
        let pp = b.input("positions", [nt, 1, 1, 1], DType::I32);
        // The store node is cell-addressed; the model graph's `cells` input is
        // declared ahead of its first consumer and filled with the identity map.
        b.precreate_cells_input(nt);
        let _store = b.kvcache_store(0, k, v, n_ctx);
        let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: nk_h,
                hd,
                hd_kv: hd,
                nkt,
                scale,
            },
        );
        b.output(at);
        let mut g = b.build();
        let mut alloc = GraphAllocator::new();
        assert!(alloc.enable_cuda(), "cuda device required");
        alloc.set_kv_format(KvFormat::Q8_0);
        if !graphs {
            alloc.disable_graphs_for_test();
        }
        sched.assign_backends(&mut g, &alloc);
        // Every F32 input stays on the CPU too, so the whole compute body is one
        // CUDA split and all four inputs reach it through the scheduler's
        // cross-backend staging — the path that gives `positions` a staged
        // buffer id different from its node id.
        for id in [q, k, v] {
            g.nodes[id].backend = Some(crate::graph::Backend::CPU);
        }
        alloc.alloc_graph(&g).unwrap();
        (g, alloc)
    };
    let (g_cap, mut cap) = setup(true);
    let (g_ref, mut refr) = setup(false);

    let step = |sched: &BackendScheduler,
                g: &crate::graph::ComputeGraph,
                alloc: &mut GraphAllocator|
     -> Vec<f32> {
        alloc.fill_input(g, "q", &qs).unwrap();
        alloc.fill_input(g, "k", &ks).unwrap();
        alloc.fill_input(g, "v", &vs).unwrap();
        alloc.fill_input_i32(g, "cells", &cells_u32).unwrap();
        alloc.fill_input_i32(g, "positions", &pos_u32).unwrap();
        sched.execute(g, alloc).unwrap();
        alloc.copy_to_cpu(g.outputs[0]).unwrap()
    };

    let got = step(&sched, &g_cap, &mut cap);
    let want = step(&sched, &g_ref, &mut refr);
    assert_eq!(
        got, want,
        "the staged prefill output differs from the graphs-disabled reference"
    );
    assert!(
        got.iter().any(|x| *x != 0.0),
        "the attention output is all zero: the fixture is vacuous"
    );

    // #1202: the plane is sized by the *window* (`max(position) + 1 == nt`)
    // rounded up to PLANE_ROW_BUCKET, not by the 1024-row arena the Attn node's
    // KV region provides. The staging plane is two f16 K/V planes of
    // `kv_rows * nkt` halves (`2 * kv_rows * nkt * 2` bytes).
    let rows = crate::graph::cuda_backend::plane_rows(n_ctx, nt);
    assert_eq!(
        rows,
        crate::graph::cuda_backend::PLANE_ROW_BUCKET,
        "one bucket"
    );
    let plane = 2 * (rows * nkt * 2);
    let arena = 2 * (n_ctx * nkt * 2);
    assert_eq!(
        cap.cuda_mut().unwrap().kv_stage_bytes_for_test(),
        plane,
        "the plane must be sized by the window ({rows} rows), not by the {n_ctx}-row arena"
    );
    assert!(
        plane < arena,
        "the window-bucketed plane must be smaller than the arena-sized one"
    );
}

// 8d: split-K decode attention parity (nt == 1 routes to the split path).
// nkv = 3 exercises EMPTY splits (positions[0] = 2 → splits 3..7 have no
// rows); nkv = 37 exercises a partial last split with SPLITS = 8. Both KV
// layouts checked. Reference: cpu_gqa_attn over the same KV (zero rows +
// one stored row).
#[test]
fn cuda_attn_split_decode_parity() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    // D3-4 L1: shape 2 (hd=128) drives the hybrid kernel on the
    // kv_f16=true arm — n_ctx 4200 covers the runtime rpw dispatch
    // boundary (nkv 1920 -> rpw 15 -> 1-warp body; nkv 1921 -> rpw 16 ->
    // 4-warp body), full 32-row windows and chunk boundaries; shape 1
    // (hd=8) keeps covering the plain 1-warp kernel. n_ctx of shape 1 is
    // sized so pos0 can sweep the ATTN_SPLITS=32 chunk boundaries: full
    // splits, a partially-filled split, and trailing idle splits
    // (mx=-INF/S=0 partials) all get exercised (nkv = pos0 + 1).
    for (nh, nk_h, hd, n_ctx, pos0s) in [
        (
            4usize,
            2usize,
            8usize,
            208usize,
            [2usize, 32, 62, 63, 64, 126, 127, 128, 190, 206, 207],
        ),
        // #851: the hd-64 element 4-cell body (four 8-lane groups, 8 dims per
        // lane) — the 0.5B decode shape. The pos0 sweep covers full/partial
        // groups and idle splits at the same boundaries.
        (
            4usize,
            2usize,
            64usize,
            208usize,
            [2usize, 32, 62, 63, 64, 126, 127, 128, 190, 206, 207],
        ),
        (
            4usize,
            2usize,
            128usize,
            4200usize,
            [2usize, 32, 63, 64, 127, 128, 1023, 1919, 1920, 4094, 4095],
        ),
        // D3-6 2a: the 14B GQA geometry (40:8, gqa=5) drives the
        // GQA-batched kernel (grid (ATTN_SPLITS, 8), 160 threads) on the
        // same pos0 sweep — the 1920/1921 boundary picks between the
        // bitwise 1-warp incumbent (nkv 1920) and the batched body
        // (nkv 1921), and 4094/4095 cover full-window chunk tails.
        (
            40usize,
            8usize,
            128usize,
            4200usize,
            [2usize, 32, 63, 64, 127, 128, 1023, 1919, 1920, 4094, 4095],
        ),
        // D3-6 2a: the 7B GQA geometry (28:4, gqa=7 → 224-thread blocks).
        // nkv 2808 (pos0 2807) reproduces the in-situ decode-step shape at
        // the divergence point seen in the 7B greedy gate.
        (
            28usize,
            4usize,
            128usize,
            4200usize,
            [2usize, 32, 63, 64, 127, 128, 1919, 1920, 2807, 4094, 4095],
        ),
    ] {
        let nkt = nk_h * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        for kv_f16 in [false, true] {
            for pos0 in pos0s {
                let nkv = pos0 + 1;
                cb.set_kv_f16_for_test(kv_f16);
                let mut b = GraphBuilder::new();
                let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
                let k = b.input("k", [nkt, 1, 1, 1], DType::F32);
                let v = b.input("v", [nkt, 1, 1, 1], DType::F32);
                let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
                let store = b.kvcache_store(0, k, v, n_ctx);
                let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
                let at = b.attn(
                    q,
                    load,
                    pp,
                    AttnMode::Gqa,
                    AttnMeta {
                        layer: 0,
                        n_head: nh,
                        n_head_kv: nk_h,
                        hd,
                        hd_kv: hd,
                        nkt,
                        scale,
                    },
                );
                b.output(at);
                let g = b.build();

                let (xb_q, xb_k, xb_v) = (
                    cb.alloc_buffer(nh * hd),
                    cb.alloc_buffer(nkt),
                    cb.alloc_buffer(nkt),
                );
                let xb_p = cb.alloc_buffer(1);
                let ob_at = cb.alloc_buffer(nh * hd);
                let (kreg, vreg) = (cb.alloc_buffer(nkt * n_ctx), cb.alloc_buffer(nkt * n_ctx));

                let qs: Vec<f32> = (0..nh * hd)
                    .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
                    .collect();
                let ks: Vec<f32> = (0..nkt)
                    .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
                    .collect();
                let vs: Vec<f32> = (0..nkt)
                    .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
                    .collect();
                let pb = vec![f32::from_bits(pos0 as u32)];
                let to_half = |x: &[f32]| -> Vec<f32> {
                    x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
                };
                let (ks_r, vs_r) = if kv_f16 {
                    (to_half(&ks), to_half(&vs))
                } else {
                    (ks.clone(), vs.clone())
                };
                cb.write_host(xb_q, &qs).unwrap();
                cb.write_host(xb_k, &ks).unwrap();
                cb.write_host(xb_v, &vs).unwrap();
                cb.write_host(xb_p, &pb).unwrap();
                cb.write_host(kreg, &vec![0f32; nkt * n_ctx]).unwrap();
                cb.write_host(vreg, &vec![0f32; nkt * n_ctx]).unwrap();

                cb.exec_ids(
                    &g.nodes[store],
                    &[xb_k, xb_v, xb_p],
                    kreg,
                    Some((kreg, vreg)),
                )
                .unwrap();
                cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
                    .unwrap();

                let mut kfull = vec![0f32; nkt * n_ctx];
                let mut vfull = vec![0f32; nkt * n_ctx];
                kfull[pos0 * nkt..(pos0 + 1) * nkt].copy_from_slice(&ks_r);
                vfull[pos0 * nkt..(pos0 + 1) * nkt].copy_from_slice(&vs_r);
                let mut aref = vec![0f32; nh * hd];
                crate::graph::cpu_backend::cpu_gqa_attn(
                    &qs,
                    &kfull,
                    &vfull,
                    &crate::graph::cpu_backend::causal_span(&[pos0]),
                    1,
                    nh,
                    nk_h,
                    hd,
                    hd,
                    nkt,
                    &mut aref,
                    scale,
                )
                .unwrap();
                let agot = cb.copy_to_host(ob_at).unwrap();
                assert_close(
                    &format!("attn_split(f16kv={kv_f16}, nkv={nkv})"),
                    &agot,
                    &aref,
                    1e-4,
                );
            }
        }
    }

    // D3-6 2a: kernel-level gate of the calibrated tolerance package on
    // realistic outlier-scale data (docs/CUDA_OPTIMIZATION.md §2D D3a:
    // residual |q|~50, V outliers ±127 — the h4w body measured 6.5e-5
    // vs CPU on this class, the incumbent 3.8e-5). The GQA-batched body
    // shares the h4w window loop verbatim, so the same ≤1e-4 bound
    // applies; 14B geometry (40:8, gqa=5) inside the batched regime
    // (nkv 1921 / 4096, f16 KV).
    for pos0 in [1920usize, 4095usize] {
        let (nh, nk_h, hd, n_ctx) = (40usize, 8usize, 128usize, 4200usize);
        let nkt = nk_h * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let nkv = pos0 + 1;
        cb.set_kv_f16_for_test(true);
        let mut b = GraphBuilder::new();
        let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
        let k = b.input("k", [nkt, 1, 1, 1], DType::F32);
        let v = b.input("v", [nkt, 1, 1, 1], DType::F32);
        let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
        let store = b.kvcache_store(0, k, v, n_ctx);
        let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: nk_h,
                hd,
                hd_kv: hd,
                nkt,
                scale,
            },
        );
        b.output(at);
        let g = b.build();

        let (xb_q, xb_k, xb_v) = (
            cb.alloc_buffer(nh * hd),
            cb.alloc_buffer(nkt),
            cb.alloc_buffer(nkt),
        );
        let xb_p = cb.alloc_buffer(1);
        let ob_at = cb.alloc_buffer(nh * hd);
        let (kreg, vreg) = (cb.alloc_buffer(nkt * n_ctx), cb.alloc_buffer(nkt * n_ctx));

        // Outlier scale: q residual |q|~50-60, V outliers |v|~140 (f16
        // representable); K stays at the tame scale like the D3a probe.
        let qs: Vec<f32> = (0..nh * hd)
            .map(|i| (((i * 37) % 19) as f32 / 5.0 - 1.9) * 30.0)
            .collect();
        let ks: Vec<f32> = (0..nkt)
            .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
            .collect();
        let vs: Vec<f32> = (0..nkt)
            .map(|i| (((i * 57) % 11) as f32 / 3.0 - 1.8) * 80.0)
            .collect();
        let pb = vec![f32::from_bits(pos0 as u32)];
        let to_half = |x: &[f32]| -> Vec<f32> {
            x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
        };
        let (ks_r, vs_r) = (to_half(&ks), to_half(&vs));
        cb.write_host(xb_q, &qs).unwrap();
        cb.write_host(xb_k, &ks).unwrap();
        cb.write_host(xb_v, &vs).unwrap();
        cb.write_host(xb_p, &pb).unwrap();
        cb.write_host(kreg, &vec![0f32; nkt * n_ctx]).unwrap();
        cb.write_host(vreg, &vec![0f32; nkt * n_ctx]).unwrap();

        cb.exec_ids(
            &g.nodes[store],
            &[xb_k, xb_v, xb_p],
            kreg,
            Some((kreg, vreg)),
        )
        .unwrap();
        cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
            .unwrap();

        let mut kfull = vec![0f32; nkt * n_ctx];
        let mut vfull = vec![0f32; nkt * n_ctx];
        kfull[pos0 * nkt..(pos0 + 1) * nkt].copy_from_slice(&ks_r);
        vfull[pos0 * nkt..(pos0 + 1) * nkt].copy_from_slice(&vs_r);
        let mut aref = vec![0f32; nh * hd];
        crate::graph::cpu_backend::cpu_gqa_attn(
            &qs,
            &kfull,
            &vfull,
            &crate::graph::cpu_backend::causal_span(&[pos0]),
            1,
            nh,
            nk_h,
            hd,
            hd,
            nkt,
            &mut aref,
            scale,
        )
        .unwrap();
        let agot = cb.copy_to_host(ob_at).unwrap();
        assert_close(
            &format!("attn_split_gqa_batched_outlier(nkv={nkv})"),
            &agot,
            &aref,
            1e-4,
        );
    }
}

// ─── #1200: host-side nkv regime for the hd-128 f16 decode split attention ───

/// #1200: the pure half of the host-side regime — the boundary arithmetic
/// mirrors the CUDA hybrid gate, the hint→regime map is exact, and a captured
/// graph's regime constraint only matches the positions bound that reproduces
/// it. No device needed.
#[test]
fn cuda_attn_regime_mapping_mirrors_the_hybrid_gate() {
    use crate::cuda::{
        ATTN_REGIME_DUAL, ATTN_REGIME_HYBRID, ATTN_REGIME_INCUMBENT, ATTN_SPLITS, H4W_MIN_NKV,
        H4W_MIN_RPW,
    };
    use crate::graph::cuda_backend::{
        attn_regime_captured_ok, attn_regime_constraint, attn_regime_for_rows,
    };
    // The CUDA hybrid kernel returns early unless `ceil(ceil(nkv / ATTN_SPLITS)
    // / 4) >= H4W_MIN_RPW`, and the incumbent early-exits from the same
    // predicate; H4W_MIN_NKV restates that boundary for the host.
    assert_eq!(H4W_MIN_NKV, 1921);
    for nkv in 1usize..=5000 {
        let chunk = (nkv + ATTN_SPLITS - 1) / ATTN_SPLITS;
        let rpw = (chunk + 3) / 4;
        assert_eq!(
            rpw >= H4W_MIN_RPW,
            nkv >= H4W_MIN_NKV,
            "nkv={nkv}: the hybrid gate and H4W_MIN_NKV disagree"
        );
    }
    assert_eq!(attn_regime_for_rows(0), ATTN_REGIME_DUAL);
    assert_eq!(attn_regime_for_rows(1), ATTN_REGIME_INCUMBENT);
    assert_eq!(attn_regime_for_rows(H4W_MIN_NKV - 1), ATTN_REGIME_INCUMBENT);
    assert_eq!(attn_regime_for_rows(H4W_MIN_NKV), ATTN_REGIME_HYBRID);
    assert_eq!(attn_regime_for_rows(8192), ATTN_REGIME_HYBRID);
    // A dual launch constrains nothing; each single-sibling launch records its
    // own bit.
    assert_eq!(attn_regime_constraint(ATTN_REGIME_DUAL), 0);
    assert_eq!(attn_regime_constraint(ATTN_REGIME_INCUMBENT), 1);
    assert_eq!(attn_regime_constraint(ATTN_REGIME_HYBRID), 2);
    // Captured-graph identity: an unconstrained capture replays for any bound;
    // an incumbent-only capture is refused once the bound reaches the hybrid's
    // side (and vice versa); unknown and impossible mixes are refused.
    assert!(attn_regime_captured_ok(0, ATTN_REGIME_DUAL));
    assert!(attn_regime_captured_ok(0, ATTN_REGIME_INCUMBENT));
    assert!(attn_regime_captured_ok(0, ATTN_REGIME_HYBRID));
    assert!(attn_regime_captured_ok(1, ATTN_REGIME_INCUMBENT));
    assert!(!attn_regime_captured_ok(1, ATTN_REGIME_HYBRID));
    assert!(!attn_regime_captured_ok(1, ATTN_REGIME_DUAL));
    assert!(attn_regime_captured_ok(2, ATTN_REGIME_HYBRID));
    assert!(!attn_regime_captured_ok(2, ATTN_REGIME_INCUMBENT));
    assert!(!attn_regime_captured_ok(2, ATTN_REGIME_DUAL));
    assert!(!attn_regime_captured_ok(3, ATTN_REGIME_INCUMBENT));
    assert!(!attn_regime_captured_ok(3, ATTN_REGIME_HYBRID));
    assert!(!attn_regime_captured_ok(3, ATTN_REGIME_DUAL));
}

/// #1200: launching only the live sibling must not move a bit. On the f16
/// hd = 128 decode path the same Attn node runs (a) with no positions hint —
/// the pre-#1200 dual self-gating launch (regime 0) — (b) incumbent-only
/// (regime 1) and (c) hybrid-only (regime 2), across the 1920/1921 boundary and
/// beyond. The hint-selected regime must be bitwise identical to the dual
/// launch and agree with the CPU reference; incumbent-only and dual must differ
/// once the hybrid owns the nkv, which is what makes the re-capture gate
/// non-vacuous.
#[test]
fn cuda_attn_split_regime_matches_dual_and_picks_the_live_sibling() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _bound = cb.bind();
    use crate::cuda::{
        ATTN_REGIME_DUAL, ATTN_REGIME_HYBRID, ATTN_REGIME_INCUMBENT, H4W_MIN_NKV, KV_LAYOUT_F16,
    };
    use crate::graph::cuda_backend::attn_regime_for_rows;
    let (nh, nk_h, hd, n_ctx) = (4usize, 2usize, 128usize, 4200usize);
    let nkt = nk_h * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    cb.set_kv_f16_for_test(true);
    let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    for pos0 in [2usize, 1919, 1920, 2047, 4095] {
        let nkv = pos0 + 1;
        // Fixture copied from `cuda_attn_split_decode_parity`: store row `pos0`
        // into a zeroed f16 KV arena, then the split attention at position pos0.
        let mut b = GraphBuilder::new();
        let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
        let k = b.input("k", [nkt, 1, 1, 1], DType::F32);
        let v = b.input("v", [nkt, 1, 1, 1], DType::F32);
        let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
        let store = b.kvcache_store(0, k, v, n_ctx);
        let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: nk_h,
                hd,
                hd_kv: hd,
                nkt,
                scale,
            },
        );
        b.output(at);
        let g = b.build();

        let (xb_q, xb_k, xb_v) = (
            cb.alloc_buffer(nh * hd),
            cb.alloc_buffer(nkt),
            cb.alloc_buffer(nkt),
        );
        let xb_p = cb.alloc_buffer(1);
        let ob_at = cb.alloc_buffer(nh * hd);
        let (kreg, vreg) = (cb.alloc_buffer(nkt * n_ctx), cb.alloc_buffer(nkt * n_ctx));

        let qs: Vec<f32> = (0..nh * hd)
            .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
            .collect();
        let ks: Vec<f32> = (0..nkt)
            .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
            .collect();
        let vs: Vec<f32> = (0..nkt)
            .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
            .collect();
        let to_half = |x: &[f32]| -> Vec<f32> {
            x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
        };
        let (ks_r, vs_r) = (to_half(&ks), to_half(&vs));
        let pb = vec![f32::from_bits(pos0 as u32)];
        cb.write_host(xb_q, &qs).unwrap();
        cb.write_host(xb_k, &ks).unwrap();
        cb.write_host(xb_v, &vs).unwrap();
        cb.write_host(xb_p, &pb).unwrap();
        cb.write_host(kreg, &vec![0f32; nkt * n_ctx]).unwrap();
        cb.write_host(vreg, &vec![0f32; nkt * n_ctx]).unwrap();
        cb.exec_ids(
            &g.nodes[store],
            &[xb_k, xb_v, xb_p],
            kreg,
            Some((kreg, vreg)),
        )
        .unwrap();

        // (1) Direct state calls: each regime in turn. Only the live sibling
        //     computes; the hint-selected regime must equal the dual launch.
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for regime in [ATTN_REGIME_DUAL, ATTN_REGIME_INCUMBENT, ATTN_REGIME_HYBRID] {
            cb.state.gqa_attn_split(
                cb.ptr_of(xb_q).unwrap(),
                cb.ptr_of(kreg).unwrap(),
                cb.ptr_of(vreg).unwrap(),
                cb.ptr_of(ob_at).unwrap(),
                cb.ptr_of(xb_p).unwrap(),
                crate::cuda::AttnWindow::Causal.code(),
                nh,
                nk_h,
                hd,
                scale,
                KV_LAYOUT_F16,
                nkt * 2,
                regime,
            );
            outs.push(cb.copy_to_host(ob_at).unwrap());
        }
        let live = if nkv >= H4W_MIN_NKV {
            ATTN_REGIME_HYBRID
        } else {
            ATTN_REGIME_INCUMBENT
        };
        assert_eq!(
            to_bits(&outs[live as usize]),
            to_bits(&outs[ATTN_REGIME_DUAL as usize]),
            "nkv={nkv}: the hint-selected regime must be bitwise identical to the dual launch"
        );
        if nkv >= H4W_MIN_NKV {
            // Non-vacuity for the re-capture gate: the incumbent-only launch is
            // a different arithmetic order from the hybrid, so replaying an
            // incumbent-only capture past the threshold would show up bitwise.
            assert_ne!(
                to_bits(&outs[ATTN_REGIME_INCUMBENT as usize]),
                to_bits(&outs[ATTN_REGIME_DUAL as usize]),
                "nkv={nkv}: incumbent-only and dual produced identical bits; the regime gate would be untestable"
            );
        }
        // Every regime stays inside the established f16 split tolerance.
        let mut kfull = vec![0f32; nkt * n_ctx];
        let mut vfull = vec![0f32; nkt * n_ctx];
        kfull[pos0 * nkt..(pos0 + 1) * nkt].copy_from_slice(&ks_r);
        vfull[pos0 * nkt..(pos0 + 1) * nkt].copy_from_slice(&vs_r);
        let mut aref = vec![0f32; nh * hd];
        crate::graph::cpu_backend::cpu_gqa_attn(
            &qs,
            &kfull,
            &vfull,
            &crate::graph::cpu_backend::causal_span(&[pos0]),
            1,
            nh,
            nk_h,
            hd,
            hd,
            nkt,
            &mut aref,
            scale,
        )
        .unwrap();
        for (i, got) in outs.iter().enumerate() {
            assert_close(
                &format!("attn_split_regime(regime={i}, nkv={nkv})"),
                got,
                &aref,
                1e-4,
            );
        }

        // (2) Through the node dispatch: the `positions` plane-row hint picks
        //     the regime (0 stays dual; nkv picks the live sibling), and the
        //     output stays bitwise identical to the dual launch.
        for hint in [0usize, nkv] {
            cb.note_plane_rows(hint);
            assert_eq!(
                cb.decode_attn_regime(hd, false),
                attn_regime_for_rows(hint),
                "nkv={nkv}: hint {hint} mapped to the wrong regime"
            );
            cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
                .unwrap();
            let got = cb.copy_to_host(ob_at).unwrap();
            assert_eq!(
                to_bits(&got),
                to_bits(&outs[ATTN_REGIME_DUAL as usize]),
                "nkv={nkv} hint={hint}: node dispatch output differs from the dual launch"
            );
        }
        // A windowed attention and a non-128 head dim never take the host
        // regime.
        assert_eq!(cb.decode_attn_regime(hd, true), ATTN_REGIME_DUAL);
        assert_eq!(cb.decode_attn_regime(64, false), ATTN_REGIME_DUAL);
    }
}

/// #1200: the regime must reach the Attn node through the **real allocator and
/// scheduler**, not only through the backend's test seams. In a model graph the
/// `positions` input is I32, so `supports_op` puts it on the CPU backend and the
/// CUDA Attn node reads a cross-backend staging copy; the bound the host
/// announces in `fill_input_i32` (`max(position)+1`) is the scalar the regime
/// and the replay check read. This test builds that shape, crosses
/// `H4W_MIN_NKV` and asserts the capture identity and outputs.
#[test]
fn cuda_attn_regime_reaches_the_attn_node_through_the_allocator() {
    let _guard = crate::cuda::CudaState::model_load_guard();
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    use crate::cuda::H4W_MIN_NKV;
    use crate::graph::cuda_backend::attn_regime_for_rows;
    let (nh, nk_h, hd, n_ctx) = (4usize, 2usize, 128usize, 4100usize);
    let nkt = nk_h * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let sched = BackendScheduler::new();

    // Deterministic f16 KV rows for every cell, packed two halves per f32 slot.
    let pack = |vals: &[f32]| -> Vec<f32> {
        vals.chunks(2)
            .map(|c| {
                let h0 = half::f16::from_f32(c[0]).to_bits() as u32;
                let h1 = c
                    .get(1)
                    .map(|&x| half::f16::from_f32(x).to_bits() as u32)
                    .unwrap_or(0);
                f32::from_bits(h0 | (h1 << 16))
            })
            .collect()
    };
    let kvals: Vec<f32> = (0..nkt * n_ctx)
        .map(|i| ((i * 37) % 29) as f32 / 8.0 - 1.75)
        .collect();
    let vvals: Vec<f32> = (0..nkt * n_ctx)
        .map(|i| ((i * 57) % 23) as f32 / 7.0 - 1.5)
        .collect();
    let (kpack, vpack) = (pack(&kvals), pack(&vvals));
    let qs: Vec<f32> = (0..nh * hd)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();

    let setup = |graphs: bool| -> (crate::graph::ComputeGraph, GraphAllocator) {
        let mut b = GraphBuilder::new();
        let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
        let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
        let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: nk_h,
                hd,
                hd_kv: hd,
                nkt,
                scale,
            },
        );
        b.output(at);
        let mut g = b.build();
        let mut alloc = GraphAllocator::new();
        assert!(alloc.enable_cuda(), "cuda device required");
        alloc.set_kv_format(crate::graph::kvformat::KvFormat::F16);
        if !graphs {
            alloc.disable_graphs_for_test();
        }
        sched.assign_backends(&mut g, &alloc);
        // The model graph's only CUDA split is its compute body (every I32
        // input is CPU-assigned and staged); keep q on the CPU side too so the
        // graph has one CUDA split, as a decode graph does.
        g.nodes[q].backend = Some(crate::graph::Backend::CPU);
        alloc.alloc_graph(&g).unwrap();
        let (k_id, v_id) = alloc.kv_pair(0).unwrap();
        {
            let c = alloc.cuda_mut().unwrap();
            c.write_host(k_id, &kpack).unwrap();
            c.write_host(v_id, &vpack).unwrap();
        }
        (g, alloc)
    };
    let (g_cap, mut cap) = setup(true);
    let (g_ref, mut refr) = setup(false);

    let step = |sched: &BackendScheduler,
                g: &crate::graph::ComputeGraph,
                alloc: &mut GraphAllocator,
                pos: usize|
     -> Vec<f32> {
        alloc.fill_input(g, "q", &qs).unwrap();
        alloc.fill_input_i32(g, "positions", &[pos as u32]).unwrap();
        sched.execute(g, alloc).unwrap();
        alloc.copy_to_cpu(g.outputs[0]).unwrap()
    };

    // pos 1899/1900 warm up, 1901 captures (nkv 1902, regime 1), 1902 replays,
    // 1920 crosses H4W_MIN_NKV (drop + direct), 1922 re-captures under regime 2,
    // 1923 replays.
    let poses = [1899usize, 1900, 1901, 1902, 1920, 1921, 1922, 1923];
    let mut trace = Vec::new();
    for &pos in &poses {
        let got = step(&sched, &g_cap, &mut cap, pos);
        let want = step(&sched, &g_ref, &mut refr, pos);
        assert_eq!(
            got, want,
            "pos {pos}: candidate output diverged from the dual-launch reference"
        );
        trace.push((
            pos,
            cap.cuda_mut().unwrap().captured_count(),
            cap.cuda_mut().unwrap().captured_attn_regimes(),
        ));
    }
    // The graph has more than one CUDA split (the load and the Attn are
    // separated by the mid-graph I32 `attn_span`/`seq_ids` inputs, as in a model
    // graph), so the trace lists every captured exec's mask, sorted: the Attn
    // split is the one that carries the regime constraint, the others stay 0.
    let masks = |t: (usize, usize, Vec<u8>)| -> (usize, Vec<u8>) {
        let (pos, count, mut m) = t;
        m.sort_unstable();
        (pos, m)
    };
    let tr: Vec<(usize, Vec<u8>)> = trace.iter().cloned().map(masks).collect();
    assert_eq!(tr[0], (1899, vec![]), "trace: {trace:?}");
    assert_eq!(tr[1], (1900, vec![]), "trace: {trace:?}");
    assert_eq!(tr[2], (1901, vec![0, 1]), "trace: {trace:?}");
    assert_eq!(tr[3], (1902, vec![0, 1]), "trace: {trace:?}");
    assert_eq!(tr[4], (1920, vec![0]), "trace: {trace:?}");
    assert_eq!(tr[5], (1921, vec![0]), "trace: {trace:?}");
    assert_eq!(tr[6], (1922, vec![0, 2]), "trace: {trace:?}");
    assert_eq!(tr[7], (1923, vec![0, 2]), "trace: {trace:?}");
    // The boundary the trace walks is the same number the mapping test pins.
    assert_eq!(attn_regime_for_rows(H4W_MIN_NKV - 1), 1);
    assert_eq!(attn_regime_for_rows(H4W_MIN_NKV), 2);
}

/// #1200: a captured decode graph bakes in the D3-4 L1 regime (one sibling or
/// both), and the device-side `positions[0]` picks the live kernel at launch.
/// The backend must therefore treat the regime as part of the captured graph's
/// identity: a forward whose positions bound crosses `H4W_MIN_NKV` drops the
/// exec, re-warms, and re-captures with the other sibling — in both directions
/// — and every step stays bitwise-identical to the graphs-disabled reference
/// (which keeps the dual launch).
#[test]
fn cuda_attn_regime_recaptures_across_h4w_threshold() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let Some(mut rcb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    let (nh, nk_h, hd, n_ctx) = (4usize, 2usize, 128usize, 4100usize);
    let nkt = nk_h * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    cb.set_kv_f16_for_test(true);
    rcb.set_kv_f16_for_test(true);
    rcb.set_graphs_enabled_for_test(false);

    // A decode-shaped graph: q and positions inputs, a kvcache_load output, and
    // the nt == 1 Attn node (f16 KV, hd 128 → the D3-4 L1 dual dispatch). The
    // KV arena is pre-filled below, so no store node is needed.
    let mut b = GraphBuilder::new();
    let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
    let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
    let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
    let at = b.attn(
        q,
        load,
        pp,
        AttnMode::Gqa,
        AttnMeta {
            layer: 0,
            n_head: nh,
            n_head_kv: nk_h,
            hd,
            hd_kv: hd,
            nkt,
            scale,
        },
    );
    b.output(at);
    let g = b.build();

    // Deterministic f16 KV rows for every cell, packed two halves per f32 slot.
    let pack = |vals: &[f32]| -> Vec<f32> {
        vals.chunks(2)
            .map(|c| {
                let h0 = half::f16::from_f32(c[0]).to_bits() as u32;
                let h1 = c
                    .get(1)
                    .map(|&x| half::f16::from_f32(x).to_bits() as u32)
                    .unwrap_or(0);
                f32::from_bits(h0 | (h1 << 16))
            })
            .collect()
    };
    let kvals: Vec<f32> = (0..nkt * n_ctx)
        .map(|i| ((i * 37) % 29) as f32 / 8.0 - 1.75)
        .collect();
    let vvals: Vec<f32> = (0..nkt * n_ctx)
        .map(|i| ((i * 57) % 23) as f32 / 7.0 - 1.5)
        .collect();
    let (kpack, vpack) = (pack(&kvals), pack(&vvals));
    let qs: Vec<f32> = (0..nh * hd)
        .map(|i| ((i * 37) % 19) as f32 / 5.0 - 1.9)
        .collect();
    let slots = nkt * n_ctx / 2;

    let (xb_q, xb_p, ob_at) = (
        cb.alloc_buffer(nh * hd),
        cb.alloc_buffer(1),
        cb.alloc_buffer(nh * hd),
    );
    let (kreg, vreg) = (cb.alloc_buffer(slots), cb.alloc_buffer(slots));
    cb.write_host(xb_q, &qs).unwrap();
    cb.write_host(kreg, &kpack).unwrap();
    cb.write_host(vreg, &vpack).unwrap();
    // Disabled-graphs reference: same fixture, always the pre-#1200 dual launch.
    let (rq, rp, ro) = (
        rcb.alloc_buffer(nh * hd),
        rcb.alloc_buffer(1),
        rcb.alloc_buffer(nh * hd),
    );
    let (rk, rv) = (rcb.alloc_buffer(slots), rcb.alloc_buffer(slots));
    rcb.write_host(rq, &qs).unwrap();
    rcb.write_host(rk, &kpack).unwrap();
    rcb.write_host(rv, &vpack).unwrap();

    let poses: Vec<usize> = (1900usize..=1930).chain(1900usize..=1906).collect();
    // (pos, captured execs, captured regime masks, replayed)
    let mut observed: Vec<(usize, usize, Vec<u8>, bool)> = Vec::new();
    let mut nonzero_seen = false;
    for &pos in &poses {
        // Candidate: the scheduler protocol — fill the positions input (which
        // announces the plane-row hint), ask the backend to replay, run the
        // node loop when it declines, and close the split (which ends and
        // launches an open capture window).
        cb.write_host(xb_p, &[f32::from_bits(pos as u32)]).unwrap();
        cb.note_plane_rows(pos + 1);
        let replayed = cb.graph_replay(g.uid, (0, g.n_nodes()), g.capture_nt_hint());
        if !replayed {
            cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
                .unwrap();
        }
        cb.synchronize();
        let got = cb.copy_to_host(ob_at).unwrap();
        if got.iter().any(|x| *x != 0.0) {
            nonzero_seen = true;
        }

        // Reference: graphs off and hint 0 → the baseline's dual launch.
        rcb.write_host(rp, &[f32::from_bits(pos as u32)]).unwrap();
        rcb.note_plane_rows(0);
        rcb.exec_ids(&g.nodes[at], &[rq, rk, rp], ro, Some((rk, rv)))
            .unwrap();
        let want = rcb.copy_to_host(ro).unwrap();

        assert_eq!(
            got, want,
            "pos {pos}: host regime diverged from the dual-launch reference"
        );
        observed.push((
            pos,
            cb.captured_count(),
            cb.captured_attn_regimes(),
            replayed,
        ));
    }
    assert!(
        nonzero_seen,
        "the attention output was all zeros: the KV fixture is vacuous"
    );

    // 1900/1901 warm up; the 3rd execution (pos 1902, nkv 1903 < 1921) captures
    // under regime 1 (incumbent only) and replays until the threshold.
    assert_eq!(observed[0], (1900, 0, vec![], false));
    assert_eq!(observed[1], (1901, 0, vec![], false));
    assert_eq!(observed[2], (1902, 1, vec![1], false));
    for i in 3..=19 {
        assert_eq!(observed[i], (1900 + i, 1, vec![1], true), "step {i}");
    }
    // nkv = 1921 (pos 1920) crosses H4W_MIN_NKV: the incumbent-only exec is
    // dropped, the step runs the hybrid directly, and three direct steps later
    // (pos 1922) the graph re-captures under regime 2 (hybrid only).
    assert_eq!(observed[20], (1920, 0, vec![], false));
    assert_eq!(observed[21], (1921, 0, vec![], false));
    assert_eq!(observed[22], (1922, 1, vec![2], false));
    for i in 23..=30 {
        assert_eq!(observed[i], (1900 + i, 1, vec![2], true), "step {i}");
    }
    // Coming back below the threshold (a new sequence reusing the graph) is the
    // same rule in the other direction: drop the hybrid-only capture, re-warm,
    // re-capture incumbent-only.
    assert_eq!(observed[31], (1900, 0, vec![], false));
    assert_eq!(observed[32], (1901, 0, vec![], false));
    assert_eq!(observed[33], (1902, 1, vec![1], false));
    for i in 34..=37 {
        assert_eq!(observed[i], (1900 + i - 31, 1, vec![1], true), "step {i}");
    }
}

// ─── #1201: the host nkv regime on the packed q8_0 hd-128 decode path ───

/// #1201: the packed-q8_0 hd = 128 decode path gets the same host regime as
/// f16 (#1200). The **live** packed sibling — the kernel the regime launches —
/// must be bitwise identical to the dual launch, because the dual launch's
/// other sibling self-gates out at that nkv. The two siblings are different
/// warp geometries (1-warp 4-row windows vs 4-warp 32-row stripes) and can
/// differ bitwise from each other; the crossing gate below is the re-capture
/// canary (a stale capture replayed past the threshold diverges). Also checks
/// the node dispatch from the positions hint and the layout gates.
#[test]
fn cuda_attn_split_regime_q8_0_matches_dual_and_picks_the_live_sibling() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();
    let _bound = cb.bind();
    use crate::cuda::{
        ATTN_REGIME_DUAL, ATTN_REGIME_HYBRID, ATTN_REGIME_INCUMBENT, H4W_MIN_NKV, KV_LAYOUT_Q8_0,
    };
    use crate::graph::cuda_backend::attn_regime_for_rows;
    use crate::graph::kvformat::KvFormat;
    let (nh, nk_h, hd, n_ctx) = (4usize, 2usize, 128usize, 4200usize);
    let nkt = nk_h * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let row_elems = KvFormat::Q8_0.row_elems(nkt);
    let row_bytes = KvFormat::Q8_0.row_bytes(nkt);
    cb.set_kv_q8_for_test();
    let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    for pos0 in [2usize, 1919, 1920, 2047, 4095] {
        let nkv = pos0 + 1;
        let mut b = GraphBuilder::new();
        b.set_kv_format(KvFormat::Q8_0);
        let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
        let k = b.input("k", [nkt, 1, 1, 1], DType::F32);
        let v = b.input("v", [nkt, 1, 1, 1], DType::F32);
        let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
        let store = b.kvcache_store(0, k, v, n_ctx);
        let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: nk_h,
                hd,
                hd_kv: hd,
                nkt,
                scale,
            },
        );
        b.output(at);
        let g = b.build();

        let (xb_q, xb_k, xb_v) = (
            cb.alloc_buffer(nh * hd),
            cb.alloc_buffer(nkt),
            cb.alloc_buffer(nkt),
        );
        let xb_p = cb.alloc_buffer(1);
        let ob_at = cb.alloc_buffer(nh * hd);
        let (kreg, vreg) = (
            cb.alloc_buffer(n_ctx * row_elems),
            cb.alloc_buffer(n_ctx * row_elems),
        );
        // Q8_0-representable query (±1, amax = 1) so the dp4a K dot's per-block
        // query quantize is exact and the CPU reference stays tight (the #848
        // gate's fixture).
        let qs: Vec<f32> = (0..nh * hd)
            .map(|i| if (i * 7) % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let ks: Vec<f32> = (0..nkt)
            .map(|i| ((i * 41) % 13) as f32 / 4.0 - 1.5)
            .collect();
        let vs: Vec<f32> = (0..nkt)
            .map(|i| ((i * 57) % 11) as f32 / 3.0 - 1.8)
            .collect();
        let pb = vec![f32::from_bits(pos0 as u32)];
        cb.write_host(xb_q, &qs).unwrap();
        cb.write_host(xb_k, &ks).unwrap();
        cb.write_host(xb_v, &vs).unwrap();
        cb.write_host(xb_p, &pb).unwrap();
        cb.write_host(kreg, &vec![0f32; n_ctx * row_elems]).unwrap();
        cb.write_host(vreg, &vec![0f32; n_ctx * row_elems]).unwrap();

        cb.exec_ids(
            &g.nodes[store],
            &[xb_k, xb_v, xb_p],
            kreg,
            Some((kreg, vreg)),
        )
        .unwrap();

        // (1) Direct state calls: each regime in turn. Only the live sibling
        //     computes; the hint-selected regime must equal the dual launch.
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for regime in [ATTN_REGIME_DUAL, ATTN_REGIME_INCUMBENT, ATTN_REGIME_HYBRID] {
            cb.state.gqa_attn_split(
                cb.ptr_of(xb_q).unwrap(),
                cb.ptr_of(kreg).unwrap(),
                cb.ptr_of(vreg).unwrap(),
                cb.ptr_of(ob_at).unwrap(),
                cb.ptr_of(xb_p).unwrap(),
                crate::cuda::AttnWindow::Causal.code(),
                nh,
                nk_h,
                hd,
                scale,
                KV_LAYOUT_Q8_0,
                row_bytes,
                regime,
            );
            outs.push(cb.copy_to_host(ob_at).unwrap());
        }
        let live = if nkv >= H4W_MIN_NKV {
            ATTN_REGIME_HYBRID
        } else {
            ATTN_REGIME_INCUMBENT
        };
        assert_eq!(
            to_bits(&outs[live as usize]),
            to_bits(&outs[ATTN_REGIME_DUAL as usize]),
            "nkv={nkv}: the hint-selected packed regime must be bitwise identical to the dual launch"
        );
        // The `live == dual` assertion above is the contract: the regime drops
        // the sibling the dual launch would have self-gated out, so the output
        // bits do not move. The two packed siblings are different warp
        // geometries and are not bitwise equal to each other in general; the
        // crossing gate below catches a capture replayed past the threshold.
        // CPU reference over the dequantized stored cells.
        let pk = cb.copy_to_host(kreg).unwrap();
        let pv = cb.copy_to_host(vreg).unwrap();
        let mut kfull = vec![0f32; nkt * n_ctx];
        let mut vfull = vec![0f32; nkt * n_ctx];
        crate::graph::kvformat::unpack_q8_0_cells(&pk, nkt, 0, nkv, &mut kfull[..nkv * nkt]);
        crate::graph::kvformat::unpack_q8_0_cells(&pv, nkt, 0, nkv, &mut vfull[..nkv * nkt]);
        let mut aref = vec![0f32; nh * hd];
        crate::graph::cpu_backend::cpu_gqa_attn(
            &qs,
            &kfull,
            &vfull,
            &crate::graph::cpu_backend::causal_span(&[pos0]),
            1,
            nh,
            nk_h,
            hd,
            hd,
            nkt,
            &mut aref,
            scale,
        )
        .unwrap();
        for (i, got) in outs.iter().enumerate() {
            assert_close(
                &format!("attn_split_q8_regime(regime={i}, nkv={nkv})"),
                got,
                &aref,
                1e-4,
            );
        }

        // (2) Through the node dispatch: the positions bound picks the regime
        //     (0 stays dual; nkv picks the live sibling), bitwise == dual.
        for hint in [0usize, nkv] {
            cb.note_plane_rows(hint);
            assert_eq!(
                cb.decode_attn_regime(hd, false),
                attn_regime_for_rows(hint),
                "nkv={nkv}: packed hint {hint} mapped to the wrong regime"
            );
            cb.exec_ids(&g.nodes[at], &[xb_q, kreg, xb_p], ob_at, Some((kreg, vreg)))
                .unwrap();
            let got = cb.copy_to_host(ob_at).unwrap();
            assert_eq!(
                to_bits(&got),
                to_bits(&outs[ATTN_REGIME_DUAL as usize]),
                "nkv={nkv} hint={hint}: packed node dispatch output differs from the dual launch"
            );
        }
        // A windowed attention and a non-128 head dim never take the host regime.
        assert_eq!(cb.decode_attn_regime(hd, true), ATTN_REGIME_DUAL);
        assert_eq!(cb.decode_attn_regime(64, false), ATTN_REGIME_DUAL);
    }
}

/// #1201: a captured packed-q8_0 decode graph bakes in the regime too. The real
/// `GraphAllocator` + `BackendScheduler` path walks `nkv` across
/// `H4W_MIN_NKV` and back: the capture identity drops the old exec, re-warms and
/// re-captures with the other packed sibling, and every step is bitwise equal to
/// the graphs-disabled reference. The trace is the same as #1200's f16 gate.
#[test]
fn cuda_attn_regime_recaptures_across_h4w_threshold_q8_0() {
    let _guard = crate::cuda::CudaState::model_load_guard();
    if device().is_none() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    use crate::cuda::H4W_MIN_NKV;
    use crate::graph::cuda_backend::attn_regime_for_rows;
    use crate::graph::kvformat::KvFormat;
    let (nh, nk_h, hd, n_ctx) = (4usize, 2usize, 128usize, 4100usize);
    let nkt = nk_h * hd;
    let row_elems = KvFormat::Q8_0.row_elems(nkt);
    let scale = 1.0 / (hd as f32).sqrt();
    let sched = BackendScheduler::new();

    // Deterministic Q8_0 cells for every row, packed on the host with the same
    // quantizer the store node uses.
    let kvals: Vec<f32> = (0..nkt * n_ctx)
        .map(|i| ((i * 37) % 29) as f32 / 8.0 - 1.75)
        .collect();
    let vvals: Vec<f32> = (0..nkt * n_ctx)
        .map(|i| ((i * 57) % 23) as f32 / 7.0 - 1.5)
        .collect();
    let mut kreg = vec![0f32; n_ctx * row_elems];
    let mut vreg = vec![0f32; n_ctx * row_elems];
    let mut scratch = vec![0u8; row_elems * 4];
    for p in 0..n_ctx {
        crate::graph::kvformat::pack_q8_0_cell_into(
            &mut kreg[p * row_elems..(p + 1) * row_elems],
            nkt,
            &kvals[p * nkt..(p + 1) * nkt],
            &mut scratch,
        );
        crate::graph::kvformat::pack_q8_0_cell_into(
            &mut vreg[p * row_elems..(p + 1) * row_elems],
            nkt,
            &vvals[p * nkt..(p + 1) * nkt],
            &mut scratch,
        );
    }
    let qs: Vec<f32> = (0..nh * hd)
        .map(|i| if (i * 7) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();

    let setup = |graphs: bool| -> (crate::graph::ComputeGraph, GraphAllocator) {
        let mut b = GraphBuilder::new();
        b.set_kv_format(KvFormat::Q8_0);
        let q = b.input("q", [nh * hd, 1, 1, 1], DType::F32);
        let pp = b.input("positions", [1, 1, 1, 1], DType::I32);
        let load = b.kvcache_load(0, nkt, n_ctx, nk_h);
        let at = b.attn(
            q,
            load,
            pp,
            AttnMode::Gqa,
            AttnMeta {
                layer: 0,
                n_head: nh,
                n_head_kv: nk_h,
                hd,
                hd_kv: hd,
                nkt,
                scale,
            },
        );
        b.output(at);
        let mut g = b.build();
        let mut alloc = GraphAllocator::new();
        assert!(alloc.enable_cuda(), "cuda device required");
        alloc.set_kv_format(KvFormat::Q8_0);
        if !graphs {
            alloc.disable_graphs_for_test();
        }
        sched.assign_backends(&mut g, &alloc);
        // The model graph's only CUDA split is its compute body (every I32
        // input is CPU-assigned and staged); keep q on the CPU side too so the
        // graph has one CUDA split, as a decode graph does.
        g.nodes[q].backend = Some(crate::graph::Backend::CPU);
        alloc.alloc_graph(&g).unwrap();
        let (k_id, v_id) = alloc.kv_pair(0).unwrap();
        {
            let c = alloc.cuda_mut().unwrap();
            c.write_host(k_id, &kreg).unwrap();
            c.write_host(v_id, &vreg).unwrap();
        }
        (g, alloc)
    };
    let (g_cap, mut cap) = setup(true);
    let (g_ref, mut refr) = setup(false);

    let step = |sched: &BackendScheduler,
                g: &crate::graph::ComputeGraph,
                alloc: &mut GraphAllocator,
                pos: usize|
     -> Vec<f32> {
        alloc.fill_input(g, "q", &qs).unwrap();
        alloc.fill_input_i32(g, "positions", &[pos as u32]).unwrap();
        sched.execute(g, alloc).unwrap();
        alloc.copy_to_cpu(g.outputs[0]).unwrap()
    };

    let poses = [1899usize, 1900, 1901, 1902, 1920, 1921, 1922, 1923];
    let mut trace = Vec::new();
    for &pos in &poses {
        let got = step(&sched, &g_cap, &mut cap, pos);
        let want = step(&sched, &g_ref, &mut refr, pos);
        assert_eq!(
            got, want,
            "pos {pos}: packed candidate output diverged from the dual-launch reference"
        );
        trace.push((
            pos,
            cap.cuda_mut().unwrap().captured_count(),
            cap.cuda_mut().unwrap().captured_attn_regimes(),
        ));
    }
    let masks = |t: (usize, usize, Vec<u8>)| -> (usize, Vec<u8>) {
        let (pos, count, mut m) = t;
        m.sort_unstable();
        (pos, m)
    };
    let tr: Vec<(usize, Vec<u8>)> = trace.iter().cloned().map(masks).collect();
    assert_eq!(tr[0], (1899, vec![]), "trace: {trace:?}");
    assert_eq!(tr[1], (1900, vec![]), "trace: {trace:?}");
    assert_eq!(tr[2], (1901, vec![0, 1]), "trace: {trace:?}");
    assert_eq!(tr[3], (1902, vec![0, 1]), "trace: {trace:?}");
    assert_eq!(tr[4], (1920, vec![0]), "trace: {trace:?}");
    assert_eq!(tr[5], (1921, vec![0]), "trace: {trace:?}");
    assert_eq!(tr[6], (1922, vec![0, 2]), "trace: {trace:?}");
    assert_eq!(tr[7], (1923, vec![0, 2]), "trace: {trace:?}");
    assert_eq!(attn_regime_for_rows(H4W_MIN_NKV - 1), 1);
    assert_eq!(attn_regime_for_rows(H4W_MIN_NKV), 2);
}
