// attention (pre-split `src/cuda.rs`).
//
// Moved verbatim by the #262 layout split; declared by `src/cuda/methods.rs`,
// so `use super::*` reaches the CUDA runtime declarations and the helpers.

use super::*;

#[derive(Clone, Copy)]
struct AttnQ8Out {
    yq: *mut u8,
    ys: *mut u32,
    nktile: i32,
    kdr: i32,
    skip_f32: bool,
}

#[derive(Clone, Copy)]
struct AttnPad40Out {
    yqs: *mut u8,
    ysda: *mut u8,
    skip_f32: bool,
}

#[derive(Clone, Copy)]
enum AttnOut {
    Q8(AttnQ8Out),
    Pad40(AttnPad40Out),
}

/// #1006: which variant of the fused q8_0 attention-output epilogue ran.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AttnQ8Result {
    NotFused,
    Fused,
    FusedSkip,
}

extern "C" {
    pub(crate) fn launch_gqa_attn_f32(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        layout: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        row_bytes: usize,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // 8n: FA-style prefill attention. Returns -1 when the >48KB dynamic
    // shared-memory opt-in fails (then Rust falls back to the legacy kernel).
    // #144 item 3: `layout` is the KV tag the staging reads (f16 or packed
    // Q8_0 — the packed arm dequantizes each cell into the same f16 tile);
    // `row_bytes` is the cell's byte width and is ignored by the f16 arm.
    /// #858: one pass over a packed causal prefill window, dequantizing it into
    /// an f16 region (`arena_rows * nk * hd` halves each for K and V) so the FA
    /// tiles read it as `KV_LAYOUT_F16`. Returns -1 when the launch could not be
    /// issued — the caller then keeps the per-tile staging.
    pub(crate) fn launch_dequant_kv_q8_0_f16(
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        sk: *mut std::ffi::c_void,
        sv: *mut std::ffi::c_void,
        bound: *const i32,
        nt: i32,
        nkt: i32,
        row_bytes: usize,
        arena_rows: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn launch_fa_prefill_kv(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        nt: i32,
        layout: i32,
        row_bytes: usize,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    /// #1005: causal f16 or packed q8_0 FA prefill that also writes the
    /// record-174 qa8/sda image.
    pub(crate) fn launch_fa_prefill_kv_q8(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        nt: i32,
        layout: i32,
        row_bytes: usize,
        yq: *mut u8,
        ys: *mut u32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    /// #1006: causal Q8OUT attention preview that does not write the f32 output.
    pub(crate) fn launch_fa_prefill_kv_q8_skip(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        nt: i32,
        layout: i32,
        row_bytes: usize,
        yq: *mut u8,
        ys: *mut u32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    /// #1081: causal f16 / packed q8_0 FA prefill that writes the K-quant/
    /// legacy pad40_t activation plane for the attention output (mode 1: f32
    /// output retained; `_skip`: f32 output compiled out).
    pub(crate) fn launch_fa_prefill_kv_pad40(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        nt: i32,
        layout: i32,
        row_bytes: usize,
        yqs: *mut u8,
        ysda: *mut u8,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn launch_fa_prefill_kv_pad40_skip(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        nt: i32,
        layout: i32,
        row_bytes: usize,
        yqs: *mut u8,
        ysda: *mut u8,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn launch_gqa_attn_f32_f16kv(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_gqa_attn_split_f16kv(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        partial: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        pstr: i32,
        q8: *mut u8,
        regime: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1228: the one-launch fused partial+combine path for the f16 hd-128
    // causal incumbent decode arm.
    pub(crate) fn launch_gqa_attn_split_f16kv_fused(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        bound: *const i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        pstr: i32,
        q8: *mut u8,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_gqa_attn_split_f32kv(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        partial: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        pstr: i32,
        q8: *mut u8,
        stream: *mut std::ffi::c_void,
    );
    // C4 S2b / #848: the packed decode path (nt == 1). The 1-warp split-K
    // launch per window mode plus, at hd == 128, the packed hybrid
    // (`gqa_attn_split_partial_hybrid_q8_0`); #1201 adds the host `regime`
    // (#1200's f16 argument) so only the live sibling launches; 0 keeps the
    // dual self-gating launch.
    pub(crate) fn launch_gqa_attn_split_q8_0(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        partial: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        pstr: i32,
        row_bytes: usize,
        dp4a: i32,
        wide: i32,
        q8: *mut u8,
        regime: i32,
        stream: *mut std::ffi::c_void,
    );
    // doc 94: batched split attention for the verify shapes (1 < nt <= 16) —
    // bitwise-equal per position to the nt=1 decode split path.
    pub(crate) fn launch_gqa_attn_split_batched_f16kv(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        partial: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        pstr: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn launch_gqa_attn_split_batched_f32kv(
        q: *const f32,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        partial: *mut f32,
        bound: *const i32,
        mode: i32,
        nh: i32,
        nk: i32,
        hd: i32,
        scale: f32,
        pstr: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

/// #862: one loud line when the staging plane is refused — the attention path is
/// then the per-tile one, which is correct but pays the dequantizing repeat. Once
/// per process, like the other fallback warnings on this path.
fn warn_kv_stage_refused(need: usize, mem: &crate::graph::allocplan::DeviceMemory, injected: bool) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let why = if injected {
        "the `cuda_kv_stage_budget` injection seam is armed".to_string()
    } else {
        match mem {
            crate::graph::allocplan::DeviceMemory::Reported { free, .. } => format!(
                "free device memory is {free} B, and the plane may take at most 1/{} of it",
                crate::graph::allocplan::KV_STAGE_FREE_DIVISOR
            ),
            _ => "the device memory query did not answer".to_string(),
        }
    };
    eprintln!(
        "minfer/cuda: packed KV staging plane of {need} B refused ({why}); the prefill \
         continues on the per-tile staging route (correct, and slower by the dequantizing \
         repeat — #862)"
    );
}

impl CudaState {
    /// C4 S2b: the general nt > 1 attention kernel, layout-tagged. `row_bytes` is
    /// the KV cell's byte width (`nk * hd * {4,2}` for f32/f16,
    /// `KvFormat::Q8_0.row_bytes(nkt)` for a packed region).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_f32(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        layout: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        row_bytes: usize,
        nt: usize,
    ) {
        let stream = self.stream();
        unsafe {
            launch_gqa_attn_f32(
                q as *const f32,
                k as *const std::ffi::c_void,
                v as *const std::ffi::c_void,
                o as *mut f32,
                positions as *const i32,
                mode,
                layout,
                nh as i32,
                nk as i32,
                hd as i32,
                scale,
                row_bytes,
                nt as i32,
                stream,
            );
        }
    }

    /// doc 94: batched split attention for the verify shapes (1 < nt <= 16).
    /// Per-token nkv = positions[t]+1 with the decode path's exact
    /// attn_split_1w_body arithmetic and combine merge order, so a verify
    /// batch's logits are bitwise-equal to running the nt=1 decode path at
    /// each position (the greedy identity). The partials scratch grows to
    /// nt * SPLITS * nh * pstr — sized at warmup for the verify nt, stable
    /// within a capture window.
    pub fn gqa_attn_split_batched(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        f16_kv: bool,
        nt: usize,
    ) {
        let pstr = ((4 + hd + 3) & !3) as i32;
        const ATTN_SPLITS: usize = 32; // mirrors #define ATTN_SPLITS in src/cuda/kernels/attention_decode.cu
        let need = nt * ATTN_SPLITS * nh * (pstr as usize) * 4;
        let partial = Self::get_or_grow(&self.buf_attn_partial, need);
        let stream = self.stream();
        unsafe {
            if f16_kv {
                launch_gqa_attn_split_batched_f16kv(
                    q as *const f32,
                    k,
                    v,
                    o as *mut f32,
                    partial as *mut f32,
                    positions as *const i32,
                    mode,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    pstr,
                    nt as i32,
                    stream,
                );
            } else {
                launch_gqa_attn_split_batched_f32kv(
                    q as *const f32,
                    k,
                    v,
                    o as *mut f32,
                    partial as *mut f32,
                    positions as *const i32,
                    mode,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    pstr,
                    nt as i32,
                    stream,
                );
            }
        }
    }

    /// 8b: GQA attention over a **staged** KV cache (K/V materialized into the
    /// FA f16 tile). `layout` is the KV tag: `KV_LAYOUT_F16` reads halves and
    /// `KV_LAYOUT_Q8_0` dequantizes each packed cell while staging (#144 item 3);
    /// q/o stay f32 in both. Matches Metal's pl_gqa_attn_f16 precision class
    /// (f16 storage, f32 accumulate). `row_bytes` is the packed cell's byte
    /// width and is ignored by the f16 arm.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_kv_prefill(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        layout: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        row_bytes: usize,
        nt: usize,
        kv_rows: usize,
    ) {
        // #189's mutation seam: 1 unless `MINFER_S4_AB_MAP_REPS=2` doubles the
        // map arm's work (`s4_ab_map_reps`).
        for _ in 0..s4_ab_map_reps(mode) {
            let _ = self.gqa_attn_kv_prefill_once(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt, kv_rows,
                None,
            );
        }
        // The observation half of gate contract rule 3: the map instantiation
        // really ran. The S4 A/B resets this counter, runs one map call and one
        // span call, and asserts the map call moved it while the span did not.
        if mode == AttnWindow::Map.code() {
            crate::testfail::note_checked("cuda_attn_map_window");
        }
    }

    /// #1005: q8_0 panel-aware prefill. It always runs the prefill — the fused
    /// epilogue when the effective causal f16/q8_0 route is reached, otherwise
    /// the ordinary path — and returns true only when the fused kernel wrote the
    /// `(qa8, sda)` plane and the MmqCache entry was recorded. A causal packed
    /// cache fuses on its effective layout (f16 or q8_0) directly, or through
    /// the once-per-layer f16 staging route that keeps its staging cost. The
    /// caller owns the all-q8_0 consumer, causality and MMQ policy gates.
    /// #1006: `skip_f32` asks for the no-f32-write epilogue; it is an advisory
    /// preference (the launcher falls back to the mode-1 Q8OUT kernel, then to
    /// ordinary attention), and the cache is marked `dead_write` only when the
    /// skip kernel actually ran.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_kv_prefill_q8(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        layout: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        row_bytes: usize,
        nt: usize,
        kv_rows: usize,
        skip_f32: bool,
    ) -> bool {
        let dim = nh * hd;
        let eligible = mode == AttnWindow::Causal.code()
            && (layout == crate::cuda::KV_LAYOUT_F16 || layout == crate::cuda::KV_LAYOUT_Q8_0)
            && nt > 16
            && (hd == 64 || hd == 128)
            && !Self::no_fa_prefill()
            && dim % 256 == 0;
        if !eligible {
            let _ = self.gqa_attn_kv_prefill_once(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt, kv_rows,
                None,
            );
            return false;
        }
        let kdr = if self.mmq_kd <= 4 { 4i32 } else { 8i32 };
        let ntb = nt.div_ceil(128);
        let nchunk = dim / 32;
        let nktile = nchunk.div_ceil(kdr as usize);
        if nktile * kdr as usize != nchunk {
            let _ = self.gqa_attn_kv_prefill_once(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt, kv_rows,
                None,
            );
            return false;
        }
        let qbytes = ntb * nktile * kdr as usize * 128 * 32;
        let sbytes = ntb * nktile * kdr as usize * 128 * 8;
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, qbytes);
        let sda = Self::get_or_grow(&self.buf_sda_t, sbytes);
        if qa8.is_null() || sda.is_null() {
            let _ = self.gqa_attn_kv_prefill_once(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt, kv_rows,
                None,
            );
            return false;
        }
        let fused = self.gqa_attn_kv_prefill_once(
            q,
            k,
            v,
            o,
            positions,
            mode,
            layout,
            nh,
            nk,
            hd,
            scale,
            row_bytes,
            nt,
            kv_rows,
            Some(AttnOut::Q8(AttnQ8Out {
                yq: qa8 as *mut u8,
                ys: sda as *mut u32,
                nktile: nktile as i32,
                kdr,
                skip_f32,
            })),
        );
        if fused != AttnQ8Result::NotFused {
            crate::testfail::note_checked("cuda_attn_q80_fused");
            if fused == AttnQ8Result::FusedSkip {
                crate::testfail::note_checked("cuda_attn_q80_skip");
            }
            self.record_mmq_cache_swz(
                o as usize,
                nt,
                dim,
                kdr as usize,
                ntb,
                nktile,
                qa8 as usize,
                sda as usize,
                fused == AttnQ8Result::FusedSkip,
            );
        }
        fused != AttnQ8Result::NotFused
    }

    /// #1081/#1084: K-quant/legacy attention-output prefill. Always runs the
    /// prefill; the fused epilogue writes the pad40_t activation plane and
    /// records it in the MmqCache for the following `attn_output` MatMul, so
    /// that MatMul's `quantize_q8_0_pad40_t` prepass hits the cache instead
    /// of launching. Returns true only when the fused epilogue ran.
    ///
    /// Causal f16/packed-q8_0 FA routes with any whole-32 attention width can
    /// fuse in mode 1. When `nchunk_pad > nchunk` (e.g. 0.5B 896 = 28 chunks
    /// padded to 32), the kernel epilogue also zero-fills the padded tail
    /// chunks `[nchunk, nchunk_pad)` for every allocated 64-token block, so the
    /// plane stays byte-identical to `quantize_q8_0_pad40_t`. Mode 2
    /// (`skip_f32`) remains whole-256 only: tail widths force the mode-1 kernel
    /// (f32 output written) here, and the skip launcher refuses them.
    /// `skip_f32` is otherwise an advisory request over the strict mode-2
    /// window; launchers fall back to mode 1, then ordinary attention.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_kv_prefill_pad40(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        layout: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        row_bytes: usize,
        nt: usize,
        kv_rows: usize,
        skip_f32: bool,
    ) -> bool {
        let dim = nh * hd;
        // #1084: tail chunks are mode-1 only; the skip launcher stays whole-256.
        let skip_f32 = skip_f32 && dim % 256 == 0;
        let eligible = mode == AttnWindow::Causal.code()
            && (layout == crate::cuda::KV_LAYOUT_F16 || layout == crate::cuda::KV_LAYOUT_Q8_0)
            && nt > 16
            && (hd == 64 || hd == 128)
            && nh > 0
            && nk > 0
            && nh % nk == 0
            && !Self::no_fa_prefill()
            && dim % 32 == 0;
        if !eligible {
            let _ = self.gqa_attn_kv_prefill_once(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt, kv_rows,
                None,
            );
            return false;
        }
        let nchunk = dim / 32;
        let nchunk_pad = (nchunk + 7) & !7;
        let ntb = nt.div_ceil(64);
        let qbytes = ntb * nchunk_pad * 2048;
        let sbytes = ntb * nchunk_pad * 256;
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, qbytes);
        let sda = Self::get_or_grow(&self.buf_sda_t, sbytes);
        if qa8.is_null() || sda.is_null() {
            let _ = self.gqa_attn_kv_prefill_once(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt, kv_rows,
                None,
            );
            return false;
        }
        let fused = self.gqa_attn_kv_prefill_once(
            q,
            k,
            v,
            o,
            positions,
            mode,
            layout,
            nh,
            nk,
            hd,
            scale,
            row_bytes,
            nt,
            kv_rows,
            Some(AttnOut::Pad40(AttnPad40Out {
                yqs: qa8 as *mut u8,
                ysda: sda as *mut u8,
                skip_f32,
            })),
        );
        if fused != AttnQ8Result::NotFused {
            crate::testfail::note_checked("cuda_attn_pad40_fused");
            if fused == AttnQ8Result::FusedSkip {
                crate::testfail::note_checked("cuda_attn_pad40_skip");
            }
            self.record_mmq_cache_transposed(
                o as usize,
                nt,
                dim,
                qa8 as usize,
                sda as usize,
                fused == AttnQ8Result::FusedSkip,
            );
        }
        fused != AttnQ8Result::NotFused
    }

    #[allow(clippy::too_many_arguments)]
    fn gqa_attn_kv_prefill_once(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        layout: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        row_bytes: usize,
        nt: usize,
        kv_rows: usize,
        out: Option<AttnOut>,
    ) -> AttnQ8Result {
        let stream = self.stream();
        // 8n: prefill (nt >= 64) runs the FA-style tiled attention. The legacy
        // kernel is one block per (token, head) — K re-read per token per head
        // (7B @2K: ~132 GB/layer) with a 128-register accumulator — and measured
        // 176 ms/layer, 76% of the whole 2K prefill.
        //
        // #845: the gate is the *head dimension* — 64 or 128, the two shapes the
        // supported models use and the pair Metal's `prefill_flash_enabled`
        // accepts. It used to admit hd 128 only, which left hd 64 (Qwen2.5-0.5B
        // and the 1.5B drafts) on the legacy kernel: record 115 measured that
        // kernel at 72.7% (f16) / 78.5% (packed q8_0) of the whole hd-64
        // `pp2048`, so the same FA body now serves both head dims. The template
        // is instantiated per head dim (kernel side), and the launcher refuses a
        // third, which is the `rc != 0` fallback below.
        //
        // D5-R stage 4 (doc 86): the verify shapes (nt = d+1, i.e. 2..=9)
        // used to fall through to the legacy per-(token,head) kernel — the
        // doc 85 ledger prices that hole at ~9 ms of the 17.6 ms nt=3
        // marginal (the nt=1 split-KV path does the same KV read in 0.8 ms).
        // fa_prefill masks rows causally from the positions array ("positions
        // are data"), which is exactly the verify block's structure, so the
        // gate is lowered to nt >= 2; nt == 1 keeps the split-KV decode path.
        //
        // C8b S4: a `kv_map` window is gathered here too — the staging resolves
        // each linear window index through the runs, and the tile's per-row mask is
        // that query's row count (a map window is a prefix of the sequence's address
        // space, so the existing `gcol < limit` form stays exact).
        //
        // #144 item 3: the same FA body serves a packed cache — the staging
        // dequantizes each Q8_0 cell into the f16 tile instead of copying halves,
        // so the tensor-core QK^T/P·V stream is unchanged. The general
        // layout-tagged kernel remains the documented fallback (the `rc == -1`
        // arm below), and the packed arm reaches it with the same rounded
        // window modes.
        if nt >= 2
            && (hd == 64 || hd == 128)
            && !Self::no_fa_prefill()
            && layout != crate::cuda::KV_LAYOUT_F32
        {
            // #858: a packed *causal* prefill stages its window once per layer and
            // then runs the f16 FA body over that plane. The per-tile staging
            // dequantizes the same packed blocks once per query tile — ceil(nt/64)
            // times — which record 114 priced at 45% of a packed hd-128 launch and
            // record 115 at 29% of an hd-64 one. The plane is exactly an f16 KV
            // region (`kv_rows * nk * hd` halves for K, then V), so the kernel needs
            // no new mode; only the *causal* window is staged, because a `kv_map`
            // window resolves its cells through a run list (the plane index would
            // not be the cell) and a span window's union is not worth a second
            // device-side scan here. Both keep the per-tile staging.
            //
            // `kv_rows == 0` means the caller does not know the region's capacity
            // (direct kernel-level tests do not); a failed allocation or launch
            // also lands here, which is the documented fallback: the per-tile
            // route below, not an error.
            // #858: one query tile (`nt <= FA_TQ`) stages the window exactly once
            // in the per-tile route too, so the plane would only add a write + a
            // re-read — the verify band and short prompts keep the per-tile route.
            const FA_TQ: usize = 128; // mirrors `#define FA_TQ` in attention_prefill.cu
            let mut staged: Option<(*mut std::ffi::c_void, *mut std::ffi::c_void)> = None;
            if layout == crate::cuda::KV_LAYOUT_Q8_0
                && mode == AttnWindow::Causal.code()
                && nt > FA_TQ
                && kv_rows > 0
                && !Self::no_kv_stage()
            {
                let plane = kv_rows * nk * hd * 2; // bytes of one f16 K/V plane
                let need = 2 * plane;
                // #862: the plane is a caching scratch, so a device under memory
                // pressure must be allowed to keep its free bytes for weights and
                // pool. One eighth of what is free is the policy
                // (`allocplan::kv_stage_admitted`, pure and unit-tested); a refusal,
                // like an allocation failure below, is the documented fallback to
                // the per-tile route — never an error. `cuda_kv_stage_budget` is the
                // #147 seam that lets a gate drive the refusal for real.
                let mem = self.device_memory();
                let injected = crate::testfail::requested("cuda_kv_stage_budget");
                let admitted = !injected && crate::graph::allocplan::kv_stage_admitted(need, &mem);
                let buf = if admitted {
                    Self::get_or_grow(&self.buf_kv_stage, need)
                } else {
                    crate::testfail::note_checked("cuda_kv_stage_refused");
                    warn_kv_stage_refused(need, &mem, injected);
                    std::ptr::null_mut()
                };
                if !buf.is_null() {
                    let sk = buf;
                    let sv = unsafe { (buf as *mut u8).add(plane) as *mut std::ffi::c_void };
                    let rc = unsafe {
                        launch_dequant_kv_q8_0_f16(
                            k as *const std::ffi::c_void,
                            v as *const std::ffi::c_void,
                            sk,
                            sv,
                            positions as *const i32,
                            nt as i32,
                            (nk * hd) as i32,
                            row_bytes,
                            kv_rows as i32,
                            stream,
                        )
                    };
                    if rc == 0 {
                        staged = Some((sk, sv));
                    }
                }
            }
            let (lk, lv, llayout, lrow) = match staged {
                Some((sk, sv)) => (
                    sk as *const std::ffi::c_void,
                    sv as *const std::ffi::c_void,
                    crate::cuda::KV_LAYOUT_F16,
                    nk * hd * 2,
                ),
                None => (
                    k as *const std::ffi::c_void,
                    v as *const std::ffi::c_void,
                    layout,
                    row_bytes,
                ),
            };
            let mut fused = AttnQ8Result::NotFused;
            let rc = if let Some(out) = out {
                if mode == AttnWindow::Causal.code()
                    && (llayout == crate::cuda::KV_LAYOUT_F16
                        || llayout == crate::cuda::KV_LAYOUT_Q8_0)
                {
                    let mut rcf = -1;
                    match out {
                        AttnOut::Q8(q8) => {
                            if q8.skip_f32 {
                                rcf = unsafe {
                                    launch_fa_prefill_kv_q8_skip(
                                        q as *const f32,
                                        lk,
                                        lv,
                                        o as *mut f32,
                                        positions as *const i32,
                                        mode,
                                        nh as i32,
                                        nk as i32,
                                        hd as i32,
                                        scale,
                                        nt as i32,
                                        llayout,
                                        lrow,
                                        q8.yq,
                                        q8.ys,
                                        q8.nktile,
                                        q8.kdr,
                                        stream,
                                    )
                                };
                                if rcf == 0 {
                                    fused = AttnQ8Result::FusedSkip;
                                }
                            }
                            if fused == AttnQ8Result::NotFused {
                                rcf = unsafe {
                                    launch_fa_prefill_kv_q8(
                                        q as *const f32,
                                        lk,
                                        lv,
                                        o as *mut f32,
                                        positions as *const i32,
                                        mode,
                                        nh as i32,
                                        nk as i32,
                                        hd as i32,
                                        scale,
                                        nt as i32,
                                        llayout,
                                        lrow,
                                        q8.yq,
                                        q8.ys,
                                        q8.nktile,
                                        q8.kdr,
                                        stream,
                                    )
                                };
                                if rcf == 0 {
                                    fused = AttnQ8Result::Fused;
                                }
                            }
                        }
                        AttnOut::Pad40(p) => {
                            if p.skip_f32 {
                                rcf = unsafe {
                                    launch_fa_prefill_kv_pad40_skip(
                                        q as *const f32,
                                        lk,
                                        lv,
                                        o as *mut f32,
                                        positions as *const i32,
                                        mode,
                                        nh as i32,
                                        nk as i32,
                                        hd as i32,
                                        scale,
                                        nt as i32,
                                        llayout,
                                        lrow,
                                        p.yqs,
                                        p.ysda,
                                        stream,
                                    )
                                };
                                if rcf == 0 {
                                    fused = AttnQ8Result::FusedSkip;
                                }
                            }
                            if fused == AttnQ8Result::NotFused {
                                rcf = unsafe {
                                    launch_fa_prefill_kv_pad40(
                                        q as *const f32,
                                        lk,
                                        lv,
                                        o as *mut f32,
                                        positions as *const i32,
                                        mode,
                                        nh as i32,
                                        nk as i32,
                                        hd as i32,
                                        scale,
                                        nt as i32,
                                        llayout,
                                        lrow,
                                        p.yqs,
                                        p.ysda,
                                        stream,
                                    )
                                };
                                if rcf == 0 {
                                    fused = AttnQ8Result::Fused;
                                }
                            }
                        }
                    }
                    rcf
                } else {
                    -1
                }
            } else {
                -1
            };
            let rc = if rc == 0 {
                rc
            } else {
                unsafe {
                    launch_fa_prefill_kv(
                        q as *const f32,
                        lk,
                        lv,
                        o as *mut f32,
                        positions as *const i32,
                        mode,
                        nh as i32,
                        nk as i32,
                        hd as i32,
                        scale,
                        nt as i32,
                        llayout,
                        lrow,
                        stream,
                    )
                }
            };
            if rc == 0 {
                // The observation half (gate contract rule 3) — a gate that must
                // prove the FA path *ran* cannot read the dispatch's own answer, so
                // the chokepoint records it per layout and the parity gates assert
                // the counter moved. #144 item 3 added the packed counter; #845 the
                // f16 one, because `cuda_fa_prefill_attention_parity` at hd 64 would
                // otherwise pass on the legacy body (both are within its 5e-3 CPU
                // tolerance, so the parity alone does not pin the route). #858 adds
                // the staged counter: the packed causal gate must prove it took the
                // once-per-layer plane, not the per-tile repeat it is here to remove.
                match layout {
                    crate::cuda::KV_LAYOUT_Q8_0 => {
                        crate::testfail::note_checked("cuda_fa_prefill_q8_0");
                        if staged.is_some() {
                            crate::testfail::note_checked("cuda_fa_prefill_q8_0_staged");
                        }
                    }
                    crate::cuda::KV_LAYOUT_F16 => {
                        crate::testfail::note_checked("cuda_fa_prefill_f16")
                    }
                    _ => {}
                }
                return fused;
            }
        }
        if layout == crate::cuda::KV_LAYOUT_Q8_0 {
            // #144: the packed fallback is the general layout-tagged kernel, not
            // the f16-typed one — `launch_gqa_attn_f32_f16kv` would read the packed
            // bytes as halves.
            self.gqa_attn_f32(
                q, k, v, o, positions, mode, layout, nh, nk, hd, scale, row_bytes, nt,
            );
            return AttnQ8Result::NotFused;
        }
        unsafe {
            launch_gqa_attn_f32_f16kv(
                q as *const f32,
                k as *const std::ffi::c_void,
                v as *const std::ffi::c_void,
                o as *mut f32,
                positions as *const i32,
                mode,
                nh as i32,
                nk as i32,
                hd as i32,
                scale,
                nt as i32,
                stream,
            );
        }
        AttnQ8Result::NotFused
    }

    /// C4 S2b: the decode (nt == 1) split-K path, layout-tagged. A packed cache
    /// takes `launch_gqa_attn_split_q8_0`; f32 keeps its pre-C4 launcher.
    /// `regime` (#1200 f16, #1201 packed q8_0) chooses which half of the
    /// hd == 128 dual dispatch launches — see [`crate::cuda::ATTN_REGIME_DUAL`];
    /// the f32 launcher ignores it.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_split(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        layout: i32,
        row_bytes: usize,
        regime: i32,
    ) {
        self.gqa_attn_split_inner(
            q,
            k,
            v,
            o,
            positions,
            mode,
            nh,
            nk,
            hd,
            scale,
            layout,
            row_bytes,
            regime,
            std::ptr::null_mut(),
        );
    }

    /// #1185: the decode attention-output pad40 fusion. Runs the same
    /// split-partial + combine launches as [`Self::gqa_attn_split`], but the
    /// combine epilogue also quantizes the `o` row into the pad40 plane in
    /// `buf_q8_decode` and records it in the `MmqCache` for the following
    /// `attn_output` MatMul, so that MatMul's standalone
    /// `quantize_q8_0_pad40` launch disappears. The caller gates on the
    /// consumer window (`decode_attn_pad40`) and `MINFER_NO_DECODE_A_FUSE`;
    /// the plane is byte-identical to the standalone kernel, so outputs do
    /// not move.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_split_quant(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        layout: i32,
        row_bytes: usize,
        regime: i32,
    ) {
        let dim = nh * hd;
        let q8 = Self::get_or_grow(&self.buf_q8_decode, (dim / 32) * 40);
        self.gqa_attn_split_inner(
            q,
            k,
            v,
            o,
            positions,
            mode,
            nh,
            nk,
            hd,
            scale,
            layout,
            row_bytes,
            regime,
            q8 as *mut u8,
        );
        self.record_mmq_cache_native(o as usize, 1, dim, q8 as usize);
    }

    #[allow(clippy::too_many_arguments)]
    fn gqa_attn_split_inner(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        layout: i32,
        row_bytes: usize,
        regime: i32,
        q8: *mut u8,
    ) {
        // #189's mutation seam: 1 unless `MINFER_S4_AB_MAP_REPS=2` doubles the
        // map arm's work (`s4_ab_map_reps`). The launch is idempotent, so the
        // second issue writes the same bytes and only the cost changes.
        for _ in 0..s4_ab_map_reps(mode) {
            self.gqa_attn_split_once(
                q, k, v, o, positions, mode, nh, nk, hd, scale, layout, row_bytes, regime, q8,
            );
        }
        // The observation half of gate contract rule 3 (see `gqa_attn_kv_prefill`).
        if mode == AttnWindow::Map.code() {
            crate::testfail::note_checked("cuda_attn_map_window");
        }
    }

    /// #1185: does a decode (nt == 1) MatMul of this weight type/geometry take
    /// a pad40-activation MMVQ arm? Mirrors the nt == 1 arms of
    /// `matmul_f32_ptr_layout` (`src/cuda/methods/dispatch.rs`): those are the
    /// only arms that consult `decode_quantize_native`, so only they can hit
    /// the plane the fused attention output records. Anything else (f32/f16
    /// kernels, disabled arms, shape floors) must keep the unfused chain.
    pub fn decode_mmvq_pad40_ready(&self, ttype: TensorType, od: usize, id: usize) -> bool {
        if id == 0 || id % 32 != 0 {
            return false;
        }
        match ttype {
            TensorType::Q8_0 => id >= Self::Q80_DECODE_MIN_ID && !Self::no_q80_mmvq(),
            TensorType::Q4_K => id >= self.q4k_decode_min_id(),
            TensorType::Q5_K => {
                od.saturating_mul(id) >= Self::Q5K_DECODE_MIN_ODID && !Self::no_kq_mmvq()
            }
            TensorType::Q6_K => {
                od.saturating_mul(id) >= Self::Q6K_DECODE_MIN_ODID && !Self::no_kq_mmvq()
            }
            TensorType::Q4_0 => id >= 2048 && !Self::no_q40_mmvq(),
            TensorType::Q5_0 => id >= Self::Q50_DECODE_MIN_ID && !Self::no_q50_mmvq(),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gqa_attn_split_once(
        &self,
        q: *mut std::ffi::c_void,
        k: *mut std::ffi::c_void,
        v: *mut std::ffi::c_void,
        o: *mut std::ffi::c_void,
        positions: *mut std::ffi::c_void,
        mode: i32,
        nh: usize,
        nk: usize,
        hd: usize,
        scale: f32,
        layout: i32,
        row_bytes: usize,
        regime: i32,
        q8: *mut u8,
    ) {
        let pstr = ((4 + hd + 3) & !3) as i32;
        // `crate::cuda::ATTN_SPLITS` mirrors `#define ATTN_SPLITS` in
        // src/cuda/kernels/attention_decode.cu (and anchors H4W_MIN_NKV).
        let need = crate::cuda::ATTN_SPLITS * nh * (pstr as usize) * 4;
        let partial = Self::get_or_grow(&self.buf_attn_partial, need);
        let stream = self.stream();
        // #186: the Q8_0 decode arm's same-binary A/B control. The flag is resolved
        // once per process (`cuda::q8_kv_dp4a_enabled`) and passed as a value; the
        // launcher picks the `__dp4a` or the convert-based instantiation from it.
        // #202 adds a second, independent arm (`wide`): the K/V four-quant groups
        // are loaded with two 16-bit loads instead of four byte loads. It is only
        // meaningful on the dp4a arm, so `dp4a` already gates it in the launcher.
        let dp4a = q8_kv_dp4a_enabled();
        let wide = q8_kv_wide_enabled();
        // #1228: the f16 hd-128 causal incumbent decode attention runs as one
        // fused launch (the partial plane lives in shared memory). The same
        // binary's MINFER_NO_ATTN_FUSE=1 keeps the pair for A/B; every other
        // arm (hybrid, q8_0/f32 KV, hd != 128, windowed/non-causal, unknown
        // nkv) stays on the pair.
        let fused = layout == KV_LAYOUT_F16
            && hd == 128
            && mode == AttnWindow::Causal.code()
            && regime == crate::cuda::ATTN_REGIME_INCUMBENT
            && !crate::config::get().no_attn_fuse;
        unsafe {
            if fused {
                launch_gqa_attn_split_f16kv_fused(
                    q as *const f32,
                    k,
                    v,
                    o as *mut f32,
                    positions as *const i32,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    pstr,
                    q8,
                    stream,
                );
                crate::testfail::note_checked("cuda_attn_split_fused");
            } else if layout == KV_LAYOUT_Q8_0 {
                launch_gqa_attn_split_q8_0(
                    q as *const f32,
                    k,
                    v,
                    o as *mut f32,
                    partial as *mut f32,
                    positions as *const i32,
                    mode,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    pstr,
                    row_bytes,
                    dp4a as i32,
                    wide as i32,
                    q8,
                    regime,
                    stream,
                );
                // The observation half of gate contract rule 3: a gate that must
                // prove the int dot ran cannot read the launch's own report. The
                // chokepoint is bumped only when this call launched the dp4a arm.
                if dp4a {
                    crate::testfail::note_checked("cuda_q8_kv_dp4a");
                }
            } else if layout == KV_LAYOUT_F16 {
                launch_gqa_attn_split_f16kv(
                    q as *const f32,
                    k,
                    v,
                    o as *mut f32,
                    partial as *mut f32,
                    positions as *const i32,
                    mode,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    pstr,
                    q8,
                    regime,
                    stream,
                );
            } else {
                launch_gqa_attn_split_f32kv(
                    q as *const f32,
                    k,
                    v,
                    o as *mut f32,
                    partial as *mut f32,
                    positions as *const i32,
                    mode,
                    nh as i32,
                    nk as i32,
                    hd as i32,
                    scale,
                    pstr,
                    q8,
                    stream,
                );
            }
        }
    }
}
