// MMQ activation quantize + caches (pre-split `src/cuda.rs`).
//
// Moved verbatim by the #262 layout split; declared by `src/cuda/methods.rs`,
// so `use super::*` reaches the CUDA runtime declarations and the helpers.

use super::*;

extern "C" {
    // r51: producer-fused rms_norm/swiglu + pad40_t A-quantize (MINFER_MMQ_A_FUSE)
    pub(crate) fn launch_rms_norm_quant_f32_t(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        yqs: *mut u8,
        ysda: *mut u8,
        d: i32,
        eps: f32,
        n: i32,
        nchunk: i32,
        nchunk_pad: i32,
        ntb: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_swiglu_quant_f32_t(
        gate: *const f32,
        up: *const f32,
        dst: *mut f32,
        yqs: *mut u8,
        ysda: *mut u8,
        dim: i32,
        nt: i32,
        nchunk: i32,
        nchunk_pad: i32,
        ntb: i32,
        stream: *mut std::ffi::c_void,
    );
    // r52: mode-2 skip-write variants (MINFER_MMQ_A_FUSE=2) — same planes, no
    // f32 output write (window-safety proof: docs/CUDA_OPTIMIZATION.md P6 r52).
    pub(crate) fn launch_rms_norm_quant_nw_f32_t(
        x: *const f32,
        w: *const f32,
        yqs: *mut u8,
        ysda: *mut u8,
        d: i32,
        eps: f32,
        n: i32,
        nchunk: i32,
        ntb: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_swiglu_quant_nw_f32_t(
        gate: *const f32,
        up: *const f32,
        yqs: *mut u8,
        ysda: *mut u8,
        dim: i32,
        nt: i32,
        nchunk: i32,
        ntb: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1002: producer-fused q8_0 panel-A planes (128-token blocks, KDR
    // k-tiles, f32 scale plane) — the record-174 swizzled layout.
    pub(crate) fn launch_rms_norm_quant_swz(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        yq: *mut u8,
        ys: *mut u32,
        d: i32,
        eps: f32,
        n: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_swiglu_quant_swz(
        gate: *const f32,
        up: *const f32,
        dst: *mut f32,
        yq: *mut u8,
        ys: *mut u32,
        dim: i32,
        nt: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1006: skip-write q8_0 panel producers (no f32 output write).
    pub(crate) fn launch_rms_norm_quant_swz_nw(
        x: *const f32,
        w: *const f32,
        yq: *mut u8,
        ys: *mut u32,
        d: i32,
        eps: f32,
        n: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_swiglu_quant_swz_nw(
        gate: *const f32,
        up: *const f32,
        yq: *mut u8,
        ys: *mut u32,
        dim: i32,
        nt: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1090: dual-plane mixed producer (pad40_t + q8_0 panel swz in one pass).
    pub(crate) fn launch_rms_norm_quant_dual_f32_t(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        yqs: *mut u8,
        ysda: *mut u8,
        yq_swz: *mut u8,
        ys_swz: *mut u32,
        d: i32,
        eps: f32,
        n: i32,
        nchunk: i32,
        nchunk_pad: i32,
        ntb64: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_rms_norm_quant_dual_nw_f32_t(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        yqs: *mut u8,
        ysda: *mut u8,
        yq_swz: *mut u8,
        ys_swz: *mut u32,
        d: i32,
        eps: f32,
        n: i32,
        nchunk: i32,
        nchunk_pad: i32,
        ntb64: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_quantize_q8_0_pad40(
        x: *const f32,
        y: *mut u8,
        dim: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
        // record 127: write the blocks chunk-major (1) or row-major (0).
        cm: i32,
    );
    // #977 P1: 36-byte activation block for q8_0-weight matmuls (no sum tail).
    pub(crate) fn launch_quantize_q8_0_pad36(
        x: *const f32,
        y: *mut u8,
        dim: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
        cm: i32,
    );
    // #977 lever B: quantize + pre-swizzle into the panel kernel's qa8/sda images.
    pub(crate) fn launch_quantize_q8_0_a_swz(
        x: *const f32,
        yq: *mut u8,
        ys: *mut u32,
        dim: i32,
        nt: i32,
        ntb: i32,
        nktile: i32,
        kdr: i32,
        stream: *mut std::ffi::c_void,
    );
    // P6 r34: transposed-A q8_0 quantize prepass — emits the qs plane swizzled
    // per-64-token-block ([ntb][nchunk][2048]) and the d|ssum packed scale
    // ([ntb][nchunk][256]) for mmq_raw_nb_bt_kernel's bulk staging.
    pub(crate) fn launch_quantize_q8_0_pad40_t(
        x: *const f32,
        yqs: *mut u8,
        ysda: *mut u8,
        dim: i32,
        nt: i32,
        nchunk: i32,
        ntb: i32,
        stream: *mut std::ffi::c_void,
    );
}

impl CudaState {
    /// r60: the loaders call this when they register a quantized weight that
    /// is NOT NB-BT-consumable (not q4_K/q6_K), or a 2-D F32 matmul weight:
    /// mode-2 skip-write fused producers become unsound for such mixes (see
    /// `nb_bt_only`) and degrade to mode 1 for the rest of the process.
    /// Registration happens before the first forward, so no per-node cost.
    pub fn clear_mmq_nb_bt_only(&self) {
        self.nb_bt_only
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// #1013 test seam: read/save the process-wide NB-BT-only flag so mode-2
    /// dispatch tests are independent of what earlier tests registered.
    /// Production code reaches the flag only through
    /// [`Self::clear_mmq_nb_bt_only`] and [`Self::mmq_a_fuse_mode`].
    #[cfg(test)]
    pub(crate) fn mmq_nb_bt_only_for_test(&self) -> bool {
        self.nb_bt_only.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// #1013 test seam: restore/force the process-wide NB-BT-only flag.
    #[cfg(test)]
    pub(crate) fn set_mmq_nb_bt_only_for_test(&self, value: bool) {
        self.nb_bt_only
            .store(value, std::sync::atomic::Ordering::Relaxed);
    }

    /// r49: invalidate the MMQ A-quantize memoization. Called by the CUDA
    /// backend between non-MMQ nodes (conservative consecutive-window rule)
    /// and at split boundaries (cross-execution staleness).
    pub fn clear_mmq_cache(&self) {
        // #188: only this stream's entry — a foreign engine's window is not ours
        // to invalidate.
        self.mmq_cache.lock().unwrap().remove(&current_stream_key());
    }

    /// D3-5 1a: opt-out of the decode fused-producer A-quantize (A/B escape
    /// hatch): plain rms_norm/swiglu producers + unconditional standalone
    /// quantize per matmul.
    pub fn no_decode_a_fuse() -> bool {
        crate::config::get().no_decode_a_fuse
    }

    /// r51: record a PRODUCER-FUSED quantize result into the r49 MmqCache.
    /// The fused rms_norm/swiglu kernel wrote the pad40_t plane for `src`
    /// (the producer's f32 output device pointer) directly, so the following
    /// matmul group's `mmq_quantize_transposed` hits the cache (same
    /// (src, nt, id) key, same buf_qa8_t/buf_sda_t pointers) and skips its
    /// own prepass launch. The cache-window rules are unchanged: any
    /// non-MatMul node clears the entry (the producer's own execution is the
    /// set point — the backend's clear runs before the node executes), and
    /// `synchronize` clears it at split boundaries, so a stale plane can
    /// never be consumed. r52: `dead_write` marks mode-2 entries (the f32
    /// src was NOT written — see the mode-2 refusal guards in
    /// `mmq_quantize_transposed`/`mmq_quantize_native`).
    pub(super) fn record_mmq_cache_transposed(
        &self,
        src: usize,
        nt: usize,
        id: usize,
        qa8: usize,
        sda: usize,
        dead_write: bool,
    ) {
        let mut map = self.mmq_cache.lock().unwrap();
        let c = map.entry(current_stream_key()).or_default();
        c.active = true;
        c.key = (src, nt, id);
        c.transposed = true;
        c.qa_swz = false;
        c.swz_dedicated = false;
        c.swz_qa8 = 0;
        c.swz_sda = 0;
        c.key_swz = (0, 0, 0, 0);
        c.a_swz_key = (0, 0);
        c.dead_write = dead_write;
        c.qa8 = qa8;
        c.sda = sda;
        c.q8 = 0;
    }

    /// #1002: record a producer-fused q8_0 panel-A result in the MmqCache.
    /// The fused producer wrote the same `(qa8, sda)` planes as
    /// `mmq_quantize_a_swz` (128-token blocks, KDR k-tiles, f32 scale plane);
    /// the following q8_0 panel GEMM's `mmq_quantize_a_swz` hits this entry
    /// and skips its standalone prepass. Mode 1 leaves `dead_write` false
    /// because the f32 output was written; the #1006 skip variants pass true
    /// so a cache miss refuses instead of re-reading an unwritten buffer.
    pub(super) fn record_mmq_cache_swz(
        &self,
        src: usize,
        nt: usize,
        id: usize,
        kdr: usize,
        ntb: usize,
        nktile: usize,
        qa8: usize,
        sda: usize,
        dead_write: bool,
    ) {
        let mut map = self.mmq_cache.lock().unwrap();
        let c = map.entry(current_stream_key()).or_default();
        c.active = true;
        c.key = (src, nt, id);
        c.transposed = false;
        c.cm = false;
        c.pad36 = false;
        c.qa_swz = true;
        c.key_swz = (src, id, nt, kdr);
        c.a_swz_key = (ntb, nktile);
        c.swz_dedicated = false;
        c.dead_write = dead_write;
        c.qa8 = qa8;
        c.sda = sda;
        c.swz_qa8 = qa8;
        c.swz_sda = sda;
        c.q8 = 0;
    }

    /// #1090: record a dual-plane mixed producer in the MmqCache. The producer
    /// wrote the transposed pad40_t plane (`pad_qa8`/`pad_sda` in
    /// `buf_qa8_t`/`buf_sda_t`) and the q8_0 panel swz plane
    /// (`swz_qa8`/`swz_sda` in the dedicated `buf_swz_*` scratch) in one pass.
    /// The following legacy q/k consumers hit the transposed entry and the Q8_0
    /// v consumer hits the swz entry. `dead_write` is true for the mode-2
    /// variant: both hits must succeed, and any fallback that would re-read the
    /// unwritten f32 source refuses loudly in the existing guards.
    pub(super) fn record_mmq_cache_dual(
        &self,
        src: usize,
        nt: usize,
        id: usize,
        kdr: usize,
        ntb: usize,
        nktile: usize,
        pad_qa8: usize,
        pad_sda: usize,
        swz_qa8: usize,
        swz_sda: usize,
        dead_write: bool,
    ) {
        let mut map = self.mmq_cache.lock().unwrap();
        let c = map.entry(current_stream_key()).or_default();
        c.active = true;
        c.key = (src, nt, id);
        c.transposed = true;
        c.cm = false;
        c.pad36 = false;
        c.qa_swz = true;
        c.key_swz = (src, id, nt, kdr);
        c.a_swz_key = (ntb, nktile);
        c.swz_dedicated = true;
        c.dead_write = dead_write;
        c.qa8 = pad_qa8;
        c.sda = pad_sda;
        c.swz_qa8 = swz_qa8;
        c.swz_sda = swz_sda;
        c.q8 = 0;
    }

    /// r51: fused rms_norm + pad40_t A-quantize (MINFER_MMQ_A_FUSE=1, full
    /// MMQ gate set). Writes the f32 rms output `y` (bit-identical to
    /// [`Self::rms_norm`]) AND the transposed q8_0 plane of `y` in ONE pass,
    /// then registers the plane in the MmqCache keyed on `y`'s device
    /// pointer — the following matmul group's `prefill_mmq` hits the cache
    /// and skips its quantize launch. `n` rows × `d` dims; the caller gates
    /// on n >= 16 (prefill_mmq territory; decode/capture paths keep the
    /// unfused pair) and d % 32 == 0 (legacy raw-NB tail; whole-256 shapes
    /// keep nchunk_pad == nchunk). Plane scratch sizes match
    /// `mmq_quantize_transposed`'s exactly so the hit validation's
    /// get_or_grow returns the same pointer.
    /// Err = plane OOM (caller falls back to the unfused pair).
    pub fn rms_norm_quant(
        &self,
        x: *mut std::ffi::c_void,
        w: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
        d: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let nchunk = d / 32;
        let nchunk_pad = (nchunk + 7) & !7;
        let ntb = n.div_ceil(64);
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, ntb * nchunk_pad * 2048);
        let sda = Self::get_or_grow(&self.buf_sda_t, ntb * nchunk_pad * 256);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: rms_norm_quant plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_rms_norm_quant_f32_t(
                x as *const f32,
                w as *const f32,
                y as *mut f32,
                qa8 as *mut u8,
                sda as *mut u8,
                d as i32,
                eps,
                n as i32,
                nchunk as i32,
                nchunk_pad as i32,
                ntb as i32,
                stream,
            );
        }
        crate::testfail::note_checked("cuda_mmq_a_fuse_rms");
        self.record_mmq_cache_transposed(y as usize, n, d, qa8 as usize, sda as usize, false);
        Ok(())
    }

    /// #1090: dual-plane mixed RMSNorm producer (mode 1). Writes the f32 output
    /// `y` bit-identically to [`Self::rms_norm`], the transposed pad40_t plane
    /// (for legacy q/k) and the Q8_0 panel swz plane (for v) in one pass, and
    /// records both cache entries keyed on `y`. The caller gates on `n >= 16`,
    /// `d % 128 == 0` and the strict mixed producer map; `Err` = plane OOM
    /// (caller falls back to the mode-1 legacy producer).
    pub fn rms_norm_quant_dual(
        &self,
        x: *mut std::ffi::c_void,
        w: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
        d: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let kdr = if self.mmq_kd <= 4 { 4 } else { 8 };
        let nchunk = d / 32;
        let nchunk_pad = (nchunk + 7) & !7;
        let ntb64 = n.div_ceil(64);
        let ntb128 = n.div_ceil(128);
        let nktile = nchunk.div_ceil(kdr as usize);
        let pad_qbytes = ntb64 * nchunk_pad * 2048;
        let pad_sbytes = ntb64 * nchunk_pad * 256;
        let swz_qbytes = ntb128 * nktile * (kdr as usize) * 128 * 32;
        let swz_sbytes = ntb128 * nktile * (kdr as usize) * 128 * 8;
        let pad_qa8 = Self::get_or_grow(&self.buf_qa8_t, pad_qbytes);
        let pad_sda = Self::get_or_grow(&self.buf_sda_t, pad_sbytes);
        let swz_qa8 = Self::get_or_grow(&self.buf_swz_qa8, swz_qbytes);
        let swz_sda = Self::get_or_grow(&self.buf_swz_sda, swz_sbytes);
        if pad_qa8.is_null() || pad_sda.is_null() || swz_qa8.is_null() || swz_sda.is_null() {
            return Err("cuda: rms_norm_quant_dual plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_rms_norm_quant_dual_f32_t(
                x as *const f32,
                w as *const f32,
                y as *mut f32,
                pad_qa8 as *mut u8,
                pad_sda as *mut u8,
                swz_qa8 as *mut u8,
                swz_sda as *mut u32,
                d as i32,
                eps,
                n as i32,
                nchunk as i32,
                nchunk_pad as i32,
                ntb64 as i32,
                nktile as i32,
                kdr,
                stream,
            );
        }
        crate::testfail::note_checked("cuda_mmq_a_fuse_rms_dual");
        self.record_mmq_cache_dual(
            y as usize,
            n,
            d,
            kdr as usize,
            ntb128,
            nktile,
            pad_qa8 as usize,
            pad_sda as usize,
            swz_qa8 as usize,
            swz_sda as usize,
            false,
        );
        Ok(())
    }

    /// #1090: mode-2 (skip-f32) dual-plane producer. The f32 `y` is never
    /// written; both plane entries are recorded with `dead_write = true`, so
    /// the q/k transposed hits and the v swz hit must both land and any
    /// fallback that would re-read `y` refuses loudly.
    pub fn rms_norm_quant_dual_nw(
        &self,
        x: *mut std::ffi::c_void,
        w: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
        d: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let kdr = if self.mmq_kd <= 4 { 4 } else { 8 };
        let nchunk = d / 32;
        let nchunk_pad = (nchunk + 7) & !7;
        let ntb64 = n.div_ceil(64);
        let ntb128 = n.div_ceil(128);
        let nktile = nchunk.div_ceil(kdr as usize);
        let pad_qbytes = ntb64 * nchunk_pad * 2048;
        let pad_sbytes = ntb64 * nchunk_pad * 256;
        let swz_qbytes = ntb128 * nktile * (kdr as usize) * 128 * 32;
        let swz_sbytes = ntb128 * nktile * (kdr as usize) * 128 * 8;
        let pad_qa8 = Self::get_or_grow(&self.buf_qa8_t, pad_qbytes);
        let pad_sda = Self::get_or_grow(&self.buf_sda_t, pad_sbytes);
        let swz_qa8 = Self::get_or_grow(&self.buf_swz_qa8, swz_qbytes);
        let swz_sda = Self::get_or_grow(&self.buf_swz_sda, swz_sbytes);
        if pad_qa8.is_null() || pad_sda.is_null() || swz_qa8.is_null() || swz_sda.is_null() {
            return Err("cuda: rms_norm_quant_dual_nw plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_rms_norm_quant_dual_nw_f32_t(
                x as *const f32,
                w as *const f32,
                y as *mut f32,
                pad_qa8 as *mut u8,
                pad_sda as *mut u8,
                swz_qa8 as *mut u8,
                swz_sda as *mut u32,
                d as i32,
                eps,
                n as i32,
                nchunk as i32,
                nchunk_pad as i32,
                ntb64 as i32,
                nktile as i32,
                kdr,
                stream,
            );
        }
        crate::testfail::note_checked("cuda_mmq_a_fuse_rms_dual_nw");
        self.record_mmq_cache_dual(
            y as usize,
            n,
            d,
            kdr as usize,
            ntb128,
            nktile,
            pad_qa8 as usize,
            pad_sda as usize,
            swz_qa8 as usize,
            swz_sda as usize,
            true,
        );
        Ok(())
    }

    /// r51: fused swiglu + pad40_t A-quantize — the SwiGLU counterpart of
    /// [`Self::rms_norm_quant`]; `dst` (silu(gate)*up, `dim` = nf) is both
    /// the f32 node output and the quantize source. Registered for the
    /// immediately following down projection.
    pub fn swiglu_quant(
        &self,
        gate: *mut std::ffi::c_void,
        up: *mut std::ffi::c_void,
        dst: *mut std::ffi::c_void,
        dim: usize,
        nt: usize,
    ) -> Result<(), String> {
        let nchunk = dim / 32;
        let nchunk_pad = (nchunk + 7) & !7;
        let ntb = nt.div_ceil(64);
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, ntb * nchunk_pad * 2048);
        let sda = Self::get_or_grow(&self.buf_sda_t, ntb * nchunk_pad * 256);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: swiglu_quant plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_swiglu_quant_f32_t(
                gate as *const f32,
                up as *const f32,
                dst as *mut f32,
                qa8 as *mut u8,
                sda as *mut u8,
                dim as i32,
                nt as i32,
                nchunk as i32,
                nchunk_pad as i32,
                ntb as i32,
                stream,
            );
        }
        crate::testfail::note_checked("cuda_mmq_a_fuse_swiglu");
        self.record_mmq_cache_transposed(dst as usize, nt, dim, qa8 as usize, sda as usize, false);
        Ok(())
    }

    /// r52: mode-2 (MINFER_MMQ_A_FUSE=2) variant of [`Self::rms_norm_quant`]
    /// — SAME pad40_t plane, but the f32 output `y` is NOT written. `y` is
    /// passed only as the MmqCache key (the consuming matmuls' A pointer);
    /// its buffer is expected to be dead: consumed exclusively by the
    /// immediately following consecutive MatMul group through the plane. The
    /// entry is recorded with `dead_write = true`, so any window violation
    /// (a GEMM path that would re-quantize the unwritten buffer) refuses and
    /// fails loudly instead of reading garbage — see
    /// [`Self::mmq_a_fuse_mode`] for the dispatch conditions and
    /// docs/CUDA_OPTIMIZATION.md P6 r52 for the proof. Err = plane OOM
    /// (caller degrades to mode 1 / the unfused pair, both of which write).
    pub fn rms_norm_quant_nw(
        &self,
        x: *mut std::ffi::c_void,
        w: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
        d: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let nchunk = d / 32;
        let ntb = n.div_ceil(64);
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, ntb * nchunk * 2048);
        let sda = Self::get_or_grow(&self.buf_sda_t, ntb * nchunk * 256);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: rms_norm_quant_nw plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_rms_norm_quant_nw_f32_t(
                x as *const f32,
                w as *const f32,
                qa8 as *mut u8,
                sda as *mut u8,
                d as i32,
                eps,
                n as i32,
                nchunk as i32,
                ntb as i32,
                stream,
            );
        }
        self.record_mmq_cache_transposed(y as usize, n, d, qa8 as usize, sda as usize, true);
        Ok(())
    }

    /// r52: mode-2 counterpart of [`Self::swiglu_quant`] — same plane, the
    /// f32 `dst` is NOT written (key only). See [`Self::rms_norm_quant_nw`].
    pub fn swiglu_quant_nw(
        &self,
        gate: *mut std::ffi::c_void,
        up: *mut std::ffi::c_void,
        dst: *mut std::ffi::c_void,
        dim: usize,
        nt: usize,
    ) -> Result<(), String> {
        let nchunk = dim / 32;
        let ntb = nt.div_ceil(64);
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, ntb * nchunk * 2048);
        let sda = Self::get_or_grow(&self.buf_sda_t, ntb * nchunk * 256);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: swiglu_quant_nw plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_swiglu_quant_nw_f32_t(
                gate as *const f32,
                up as *const f32,
                qa8 as *mut u8,
                sda as *mut u8,
                dim as i32,
                nt as i32,
                nchunk as i32,
                ntb as i32,
                stream,
            );
        }
        self.record_mmq_cache_transposed(dst as usize, nt, dim, qa8 as usize, sda as usize, true);
        Ok(())
    }

    /// #1002: producer-fused RMSNorm + q8_0 panel-A plane. `y` is written
    /// bit-identically to [`Self::rms_norm`]'s output, and the record-174
    /// `(qa8, sda)` planes for `y` are written in the same pass. The caller
    /// gates on `d % 256 == 0` (the panel arm's `nchunk % 8` requirement) and
    /// `n >= 16`; store the plane in the MmqCache keyed on `y` so the
    /// immediately following q8_0 panel GEMMs skip their prepass. Err = plane
    /// OOM (the caller falls back to the unfused producer).
    pub fn rms_norm_quant_swz(
        &self,
        x: *mut std::ffi::c_void,
        w: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
        d: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let kdr = if self.mmq_kd <= 4 { 4 } else { 8 };
        let ntb = n.div_ceil(128);
        let nchunk = d / 32;
        let nktile = nchunk.div_ceil(kdr as usize);
        let qbytes = ntb * nktile * (kdr as usize) * 128 * 32;
        let sbytes = ntb * nktile * (kdr as usize) * 128 * 8;
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, qbytes);
        let sda = Self::get_or_grow(&self.buf_sda_t, sbytes);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: rms_norm_quant_swz plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_rms_norm_quant_swz(
                x as *const f32,
                w as *const f32,
                y as *mut f32,
                qa8 as *mut u8,
                sda as *mut u32,
                d as i32,
                eps,
                n as i32,
                nktile as i32,
                kdr,
                stream,
            );
        }
        self.record_mmq_cache_swz(
            y as usize,
            n,
            d,
            kdr as usize,
            ntb,
            nktile,
            qa8 as usize,
            sda as usize,
            false,
        );
        Ok(())
    }

    /// #1002: producer-fused SwiGLU + q8_0 panel-A plane — the SwiGLU
    /// counterpart of [`Self::rms_norm_quant_swz`]. `dst` is written
    /// bit-identically to [`Self::swiglu_f32`]'s output.
    pub fn swiglu_quant_swz(
        &self,
        gate: *mut std::ffi::c_void,
        up: *mut std::ffi::c_void,
        dst: *mut std::ffi::c_void,
        dim: usize,
        nt: usize,
    ) -> Result<(), String> {
        let kdr = if self.mmq_kd <= 4 { 4 } else { 8 };
        let ntb = nt.div_ceil(128);
        let nchunk = dim / 32;
        let nktile = nchunk.div_ceil(kdr as usize);
        let qbytes = ntb * nktile * (kdr as usize) * 128 * 32;
        let sbytes = ntb * nktile * (kdr as usize) * 128 * 8;
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, qbytes);
        let sda = Self::get_or_grow(&self.buf_sda_t, sbytes);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: swiglu_quant_swz plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_swiglu_quant_swz(
                gate as *const f32,
                up as *const f32,
                dst as *mut f32,
                qa8 as *mut u8,
                sda as *mut u32,
                dim as i32,
                nt as i32,
                nktile as i32,
                kdr,
                stream,
            );
        }
        self.record_mmq_cache_swz(
            dst as usize,
            nt,
            dim,
            kdr as usize,
            ntb,
            nktile,
            qa8 as usize,
            sda as usize,
            false,
        );
        Ok(())
    }

    /// #1006: skip-write variant of [`Self::rms_norm_quant_swz`]. `y` is not
    /// written; it remains the MmqCache key for the immediately following
    /// q8_0 panel consumers. The cache entry is marked `dead_write`, so any
    /// quantize path that misses this window refuses instead of reading the
    /// unwritten buffer.
    pub fn rms_norm_quant_swz_nw(
        &self,
        x: *mut std::ffi::c_void,
        w: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
        d: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let kdr = if self.mmq_kd <= 4 { 4 } else { 8 };
        let ntb = n.div_ceil(128);
        let nchunk = d / 32;
        let nktile = nchunk.div_ceil(kdr as usize);
        let qbytes = ntb * nktile * (kdr as usize) * 128 * 32;
        let sbytes = ntb * nktile * (kdr as usize) * 128 * 8;
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, qbytes);
        let sda = Self::get_or_grow(&self.buf_sda_t, sbytes);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: rms_norm_quant_swz_nw plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_rms_norm_quant_swz_nw(
                x as *const f32,
                w as *const f32,
                qa8 as *mut u8,
                sda as *mut u32,
                d as i32,
                eps,
                n as i32,
                nktile as i32,
                kdr,
                stream,
            );
        }
        self.record_mmq_cache_swz(
            y as usize,
            n,
            d,
            kdr as usize,
            ntb,
            nktile,
            qa8 as usize,
            sda as usize,
            true,
        );
        Ok(())
    }

    /// #1006: skip-write variant of [`Self::swiglu_quant_swz`]; see
    /// [`Self::rms_norm_quant_swz_nw`].
    pub fn swiglu_quant_swz_nw(
        &self,
        gate: *mut std::ffi::c_void,
        up: *mut std::ffi::c_void,
        dst: *mut std::ffi::c_void,
        dim: usize,
        nt: usize,
    ) -> Result<(), String> {
        let kdr = if self.mmq_kd <= 4 { 4 } else { 8 };
        let ntb = nt.div_ceil(128);
        let nchunk = dim / 32;
        let nktile = nchunk.div_ceil(kdr as usize);
        let qbytes = ntb * nktile * (kdr as usize) * 128 * 32;
        let sbytes = ntb * nktile * (kdr as usize) * 128 * 8;
        let qa8 = Self::get_or_grow(&self.buf_qa8_t, qbytes);
        let sda = Self::get_or_grow(&self.buf_sda_t, sbytes);
        if qa8.is_null() || sda.is_null() {
            return Err("cuda: swiglu_quant_swz_nw plane OOM".to_string());
        }
        let stream = self.stream();
        unsafe {
            launch_swiglu_quant_swz_nw(
                gate as *const f32,
                up as *const f32,
                qa8 as *mut u8,
                sda as *mut u32,
                dim as i32,
                nt as i32,
                nktile as i32,
                kdr,
                stream,
            );
        }
        self.record_mmq_cache_swz(
            dst as usize,
            nt,
            dim,
            kdr as usize,
            ntb,
            nktile,
            qa8 as usize,
            sda as usize,
            true,
        );
        Ok(())
    }
}
