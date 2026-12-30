// decode MMVQ matmuls (pre-split `src/cuda.rs`).
//
// Moved verbatim by the #262 layout split; declared by `src/cuda/methods.rs`,
// so `use super::*` reaches the CUDA runtime declarations and the helpers.

use super::*;

/// #1110 test seam: 0 = the Q5_K shape table, 1 = force v1, 2 = force v2.
#[cfg(test)]
static Q5K_KERNEL_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

extern "C" {
    pub(crate) fn launch_q4_k_q8_mmvq(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q6_k_q8_mmvq(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        blk_stride: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q5_k_q8_mmvq(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // doc 103: q4_0 / q8_0 decode MMVQ (the 8e structure on the legacy
    // f32-activation types; new code only — see src/cuda/kernels/mmvq_multi.cu).
    pub(crate) fn launch_q4_0_q8_mmvq(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q4_0_q8_mmvq_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q8_0_q8_mmvq(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q8_0_q8_mmvq_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1111: q5_0 decode MMVQ (raw 22-B block; qh high bit folded into dp4a).
    pub(crate) fn launch_q5_0_q8_mmvq(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q5_0_q8_mmvq_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1111: small-id Q5_0 MMVQ (one warp per row, 8 rows/block; id <= 1024).
    pub(crate) fn launch_q5_0_q8_mmvq_r8(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // doc 104: q8_0 p32 split-plane variants (payload plane + dense d plane)
    pub(crate) fn launch_q8_0_p32_q8_mmvq(
        plane_p: *const u8,
        plane_d: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q8_0_p32_q8_mmvq_multi(
        plane_p: *const u8,
        plane_d: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // Step 82: multi-token (nt in [2, 8]) MMVQ variants — the token loop is
    // in-block (one block per weight row, grid.y = 1), so the weight stream
    // is paid once regardless of nt (the doc 81 D5-1a dispatch hole).
    pub(crate) fn launch_q4_k_q8_mmvq_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q4_k_q8_mmvq_v2_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q5_k_q8_mmvq_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q5_k_q8_mmvq_v2_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q6_k_q8_mmvq_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        blk_stride: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q6_k_q8_mmvq_v2_multi(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        blk_stride: i32,
        stream: *mut std::ffi::c_void,
    );
    // R2: weight-streaming rework (one weight byte loaded exactly once per
    // row; uint4 loads; q6_K needs the padded 224B stride for alignment).
    pub(crate) fn launch_q4_k_q8_mmvq_v2(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1108: small-id row-per-warp Q4_K kernel (one half-warp per row).
    pub(crate) fn launch_q4_k_q8_mmvq_r8(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    // #1151: dense split-plane (dpl) Q4_K decode kernels — bitwise-identical
    // to the raw v2 / r8 forms (see the kernel comments).
    pub(crate) fn launch_q4_k_q8_mmvq_v2_dpl(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q4_k_q8_mmvq_r8_dpl(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q6_k_q8_mmvq_v2(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        blk_stride: i32,
        stream: *mut std::ffi::c_void,
    );
    // D3b-1b: pipelined q6_K MMVQ for tall rows (npair > 256); bitwise-identical
    pub(crate) fn launch_q6_k_q8_mmvq_v2_pf(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        blk_stride: i32,
        stream: *mut std::ffi::c_void,
    );
    // D4-4 L1: dense split-plane (dpl) decode kernels — bitwise-identical
    // to the padded forms, no 224B pad sectors (see the kernel comments).
    pub(crate) fn launch_q6_k_q8_mmvq_v2_pf_dpl(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        nbe: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q6_k_q8_mmvq_v2_dpl(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        nbe: i32,
        block: i32,
        stream: *mut std::ffi::c_void,
    );
    pub(crate) fn launch_q5_k_q8_mmvq_v2(
        weights: *const u8,
        acts8: *const u8,
        output: *mut f32,
        od: i32,
        id: i32,
        nt: i32,
        stream: *mut std::ffi::c_void,
    );
}

impl CudaState {
    /// doc 103: decode (nt == 1) q4_0 matmul via the MMVQ structure — dp4a
    /// over the shared pad40 q8 activation plane, one row per 256-thread
    /// block, nibble offset -8 folded into the dot via the 8*sx correction.
    pub fn q4_0_decode_mmvq(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q4_0_q8_mmvq(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// doc 103: multi-token (nt in [2, 8]) q4_0 MMVQ — same in-block token
    /// loop as the K-quant multi variants; bitwise-consistent with the
    /// nt == 1 kernel (same per-u order and reduction).
    pub fn q4_0_decode_mmvq_multi(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q4_0_q8_mmvq_multi(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// doc 103: decode (nt == 1) q8_0 matmul via the MMVQ structure — the
    /// 34-B block stride is only 2B-aligned, so the payload reads use the
    /// q6_K two-u16-halves pattern.
    pub fn q8_0_decode_mmvq(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q8_0_q8_mmvq(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// doc 103: multi-token (nt in [2, 8]) q8_0 MMVQ.
    pub fn q8_0_decode_mmvq_multi(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q8_0_q8_mmvq_multi(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// #1111: decode (nt == 1) q5_0 matmul via the MMVQ structure — q8_0
    /// activations (the shared pad40 plane), one row per 256-thread block,
    /// 32-element units round-robin across lanes. `q5_0_q8_mmvq` folds the
    /// 5th qh bit into the dp4a byte and subtracts the 16-centering once per
    /// block, streaming the raw 22-B blocks with 2-byte-half loads (no plane).
    pub fn q5_0_decode_mmvq(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q5_0_q8_mmvq(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// #1111: multi-token (nt in [2, 8]) q5_0 MMVQ — the same in-block token
    /// loop as the q4_0 multi variant; per-token arithmetic and reduction are
    /// bitwise-consistent with the nt == 1 kernel.
    pub fn q5_0_decode_mmvq_multi(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q5_0_q8_mmvq_multi(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// #1111: small-id (id <= 1024, nb <= 32) Q5_0 decode — one warp per row,
    /// eight rows per 256-thread block. At the 0.5B hidden 896 the one-row
    /// geometry had only 28 active lanes per block; this maps each row onto
    /// its own warp (28/32 active lanes, 8 rows/block) and reduces warp-only.
    pub fn q5_0_decode_mmvq_r8(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q5_0_q8_mmvq_r8(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// doc 104: decode q8_0 matmul over the p32 split planes — byte-equal
    /// arithmetic to `q8_0_decode_mmvq`, wider weight loads (uint4 x2 per
    /// 32-element unit instead of 16 scattered u16s).
    pub fn q8_0_p32_decode_mmvq(
        &self,
        pp: *const u8,
        pd: *const u8,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q8_0_p32_q8_mmvq(
                pp,
                pd,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// doc 104: multi-token p32 variant (weight words hoisted out of the
    /// token loop; bitwise-consistent with the nt == 1 p32 kernel).
    pub fn q8_0_p32_decode_mmvq_multi(
        &self,
        pp: *const u8,
        pd: *const u8,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            launch_q8_0_p32_q8_mmvq_multi(
                pp,
                pd,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// #1151: Q4_K decode dense split-plane (dpl) fast path, shared by the
    /// one-row and r8 wrappers so a single `nt == 1` call site reaches both
    /// dense geometries. Returns `true` when the plane was found and a dense
    /// kernel was launched; `false` leaves the raw path to the caller
    /// (`MINFER_Q4K_DPL=0`, `id % 256 != 0`, budget skip, map miss).
    ///
    /// `id <= 1024` (`npair <= 16`) uses the half-warp r8-dpl geometry (the
    /// raw r8 gate needs `od >= 2048`; at `id = 1024` the half-warp form wins
    /// even at `od = 1024`, e.g. `k` 67.5 -> 50.4 us in the microbenchmark);
    /// larger ids use the one-row v2-dpl. `MINFER_NO_SMALL_ID_MMVQ=1` forces
    /// the one-row geometry here too (A/B switch, same as the raw path).
    fn q4_k_decode_dpl(
        &self,
        wptr: *mut std::ffi::c_void,
        q8: *const u8,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
        stream: *mut std::ffi::c_void,
    ) -> bool {
        if !crate::config::get().q4k_dpl {
            return false;
        }
        let dwp = self
            .q4k_dpl
            .lock()
            .unwrap()
            .get(&(wptr as usize))
            .map(|cp| cp.0);
        let Some(dwp) = dwp else { return false };
        unsafe {
            if Self::q4k_dpl_uses_r8(id) && !Self::no_small_id_mmvq() {
                launch_q4_k_q8_mmvq_r8_dpl(
                    dwp as *const u8,
                    q8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            } else {
                launch_q4_k_q8_mmvq_v2_dpl(
                    dwp as *const u8,
                    q8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            }
        }
        true
    }

    /// 8e-reversal: decode (nt == 1) q4_K matmul via the llama.cpp MMVQ
    /// structure — quantize the activation row to padded 40B q8 blocks in
    /// `buf_q8_decode`, then run the dp4a one-row-per-block kernel. The
    /// caller gates on id % 32 == 0 (sub-block granularity) and the resolved
    /// #1107 device-tier floor (`CudaState::q4k_decode_min_id`: 256 on GB10,
    /// the 8e 2048 on A2000/other tiers).
    ///
    /// #1151: a dense split-plane hit runs the dense kernels instead (bitwise
    /// — see `q4_k_decode_dpl`); a map miss keeps the raw v1/v2 path below
    /// (`MINFER_Q4K_DPL=0`, `id % 256 != 0`, budget skip, allocation failure).
    pub fn q4_k_decode_mmvq(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        // D3-5 1a: consult the MmqCache first — the fused decode producers
        // (rms_norm_quant_on_gpu / swiglu_quant_off_on_gpu / #1194's
        // swiglu_f32_quant_on_gpu) recorded their
        // pad40 plane, so the matmul group following the producer skips the
        // standalone quantize launch entirely (MINFER_NO_DECODE_A_FUSE=1
        // restores the unconditional standalone launch).
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        if self.q4_k_decode_dpl(wptr, q8, out, od, id, nt, stream) {
            return;
        }
        unsafe {
            if Self::mmvq_v2(id) {
                launch_q4_k_q8_mmvq_v2(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            } else {
                launch_q4_k_q8_mmvq(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            }
        }
    }

    /// #1108: small-id (`id <= 1024`, `od >= 2048`) Q4_K decode MMVQ — the
    /// same q8 activation scratch, then the one-half-warp-per-row kernel
    /// (`q4_k_q8_mmvq_r8`). The caller gates on `CudaState::q4k_r8_eligible`;
    /// output is bitwise-equal to the one-row v2 launch at id <= 1024.
    ///
    /// #1151: a dense split-plane hit runs `q4_k_q8_mmvq_r8_dpl` (or the
    /// one-row `v2_dpl` when `MINFER_NO_SMALL_ID_MMVQ=1`); a map miss keeps the
    /// raw r8 kernel below.
    pub fn q4_k_decode_mmvq_r8(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        if self.q4_k_decode_dpl(wptr, q8, out, od, id, nt, stream) {
            return;
        }
        unsafe {
            launch_q4_k_q8_mmvq_r8(
                wptr as *const u8,
                q8 as *const u8,
                out as *mut f32,
                od as i32,
                id as i32,
                nt as i32,
                stream,
            );
        }
    }

    /// 8e follow-up: decode (nt == 1) q6_K matmul via the same MMVQ
    /// structure — the shared q8 activation scratch, then the 16-element
    /// unit dp4a kernel. `blk_stride` follows the weight registration:
    /// 224 for the padded 7e② repack, 210 for raw bytes. `block` is the #1108
    /// shape-table block size for the dense split-plane kernel
    /// (`CudaState::q6k_dpl_block_threads`); the other kernels ignore it.
    pub fn q6_k_decode_mmvq(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
        blk_stride_padded: bool,
        block: usize,
    ) {
        // D3-5 1a: consult the MmqCache first — the fused decode producers
        // (rms_norm_quant_on_gpu / swiglu_quant_off_on_gpu / #1194's
        // swiglu_f32_quant_on_gpu) recorded their
        // pad40 plane, so the matmul group following the producer skips the
        // standalone quantize launch entirely (MINFER_NO_DECODE_A_FUSE=1
        // restores the unconditional standalone launch).
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        // D4-4 L1: dense split-plane fast path (bitwise — see the
        // registration comment). Falls through to the padded kernels when
        // the plane is absent (MINFER_Q6K_DPL=0 / id not a multiple of
        // 256 / map miss). The pf-vs-loop shape gate mirrors the padded
        // dispatch below (same MINFER_Q6K_PF opt-out semantics).
        if blk_stride_padded && crate::config::get().q6k_dpl {
            let dwp = self
                .q6k_dpl
                .lock()
                .unwrap()
                .get(&(wptr as usize))
                .map(|cp| cp.0);
            if let Some(dwp) = dwp {
                unsafe {
                    let nbe = (id >> 8) as i32;
                    if id > 8192 && id <= 16384 && crate::config::get().q6k_prefetch {
                        launch_q6_k_q8_mmvq_v2_pf_dpl(
                            dwp as *const u8,
                            q8 as *const u8,
                            out as *mut f32,
                            od as i32,
                            id as i32,
                            nt as i32,
                            nbe,
                            stream,
                        );
                    } else {
                        launch_q6_k_q8_mmvq_v2_dpl(
                            dwp as *const u8,
                            q8 as *const u8,
                            out as *mut f32,
                            od as i32,
                            id as i32,
                            nt as i32,
                            nbe,
                            block as i32,
                            stream,
                        );
                    }
                }
                return;
            }
        }
        unsafe {
            if Self::mmvq_v2(id) && blk_stride_padded {
                // v2's uint4 ql/qh loads need the padded 224B stride
                // D4-2 B0 correctness fix: v2_pf processes exactly TWO units
                // per thread (u = tid, tid+256 → npair ≤ 512), but the old
                // gate (id > 8192) had no upper bound — npair=592 shapes
                // (7B ffn_down id 18944, 10 q6_K layers) silently dropped
                // units 512..591, corrupting 7B decode since D3b-1b. Guard
                // the upper bound; taller rows take the v2 loop form, which
                // walks any npair with identical per-unit arithmetic and the
                // same ascending-u accumulation order (bitwise for every
                // npair ≤ 512 shape, which keep the pipelined kernel).
                // D4-2 B1c: MINFER_Q6K_PF=0 A/Bs the pipelined form against
                // the v2 loop at these shapes (both cover the full unit set).
                if id > 8192 && id <= 16384 && crate::config::get().q6k_prefetch {
                    // D3b-1b: tall rows (npair > 256, e.g. ffn_down id 13824)
                    // run the pipelined variant (bitwise-identical, loads for
                    // both serial units issue up front).
                    launch_q6_k_q8_mmvq_v2_pf(
                        wptr as *const u8,
                        q8 as *const u8,
                        out as *mut f32,
                        od as i32,
                        id as i32,
                        nt as i32,
                        224,
                        stream,
                    );
                } else {
                    launch_q6_k_q8_mmvq_v2(
                        wptr as *const u8,
                        q8 as *const u8,
                        out as *mut f32,
                        od as i32,
                        id as i32,
                        nt as i32,
                        224,
                        stream,
                    );
                }
            } else {
                launch_q6_k_q8_mmvq(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    if blk_stride_padded { 224 } else { 210 },
                    stream,
                );
            }
        }
    }

    /// Step 82: multi-token (nt in 2..=8) q4_K matmul via the MMVQ
    /// structure with an in-block token loop — the weight stream is paid
    /// once regardless of nt (the doc 81 D5-1a dispatch hole). The
    /// nt == 1 shape floor does not apply: at nt >= 2 a weights-once
    /// kernel wins at any shape.
    pub fn q4_k_decode_mmvq_multi(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        // decode_quantize_native is nt-parameterized (the pad40 q8 plane
        // covers all nt rows), so no scratch change is needed here.
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            if Self::mmvq_v2(id) {
                launch_q4_k_q8_mmvq_v2_multi(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            } else {
                launch_q4_k_q8_mmvq_multi(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            }
        }
    }

    /// Step 82: multi-token (nt in 2..=8) q5_K matmul — the q4_K multi
    /// structure with the q5 high-bit plane folded in.
    pub fn q5_k_decode_mmvq_multi(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            if Self::q5k_use_v2(id) {
                launch_q5_k_q8_mmvq_v2_multi(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            } else {
                launch_q5_k_q8_mmvq_multi(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            }
        }
    }

    /// Step 82: multi-token (nt in 2..=8) q6_K matmul — 16-element units
    /// over q8 activations with an in-block token loop. The v2 form needs
    /// the padded 224B block stride (u32/uint4 loads); the v1 form handles
    /// the raw 210B stride too (2-byte loads).
    pub fn q6_k_decode_mmvq_multi(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
        blk_stride_padded: bool,
    ) {
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        let stride: i32 = if blk_stride_padded { 224 } else { 210 };
        unsafe {
            if blk_stride_padded && Self::mmvq_v2(id) {
                launch_q6_k_q8_mmvq_v2_multi(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stride,
                    stream,
                );
            } else {
                launch_q6_k_q8_mmvq_multi(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stride,
                    stream,
                );
            }
        }
    }

    /// 8e follow-up: decode (nt == 1) q5_K matmul via the same MMVQ
    /// structure (q4_K shape with the q5 high-bit plane folded in).
    pub fn q5_k_decode_mmvq(
        &self,
        wptr: *mut std::ffi::c_void,
        x: *mut std::ffi::c_void,
        out: *mut std::ffi::c_void,
        od: usize,
        id: usize,
        nt: usize,
    ) {
        // D3-5 1a: consult the MmqCache first — the fused decode producers
        // (rms_norm_quant_on_gpu / swiglu_quant_off_on_gpu / #1194's
        // swiglu_f32_quant_on_gpu) recorded their
        // pad40 plane, so the matmul group following the producer skips the
        // standalone quantize launch entirely (MINFER_NO_DECODE_A_FUSE=1
        // restores the unconditional standalone launch).
        let q8 = self.decode_quantize_native(x as *const f32, id, nt);
        let stream = self.stream();
        unsafe {
            if Self::q5k_use_v2(id) {
                launch_q5_k_q8_mmvq_v2(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            } else {
                launch_q5_k_q8_mmvq(
                    wptr as *const u8,
                    q8 as *const u8,
                    out as *mut f32,
                    od as i32,
                    id as i32,
                    nt as i32,
                    stream,
                );
            }
        }
    }

    /// R2: the v2 weight-streaming MMVQ kernels need full 256-element
    /// super-blocks (chunk/pair indexing) — `MINFER_MMVQ_V1=1` forces the
    /// 8e kernels for A/B on shapes that would otherwise take v2.
    pub(crate) fn mmvq_v2(id: usize) -> bool {
        id % 256 == 0 && !crate::config::get().mmvq_v1
    }

    /// #1110: Q5_K decode kernel choice (single-token and nt 2..=8). Below
    /// `Q5K_V1_MAX_ID` (or on a partial tail) the v1 sub-block kernel wins on
    /// active lanes; above it the v2 weight-streaming kernel wins (7B
    /// `ffn_down` id 18944, record 219). `MINFER_MMVQ_V1=1` still forces v1
    /// through `mmvq_v2`; q4_K/q6_K keep `mmvq_v2` unchanged. Both q5_K
    /// wrappers use this one predicate so single-token and multi-token stay
    /// bitwise-equal on every shape.
    fn q5k_use_v2(id: usize) -> bool {
        let selected = Self::mmvq_v2(id) && !Self::q5k_decode_uses_v1(id);
        #[cfg(test)]
        {
            match Q5K_KERNEL_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
                1 => return false,
                2 => return id % 256 == 0,
                _ => {}
            }
        }
        selected
    }

    /// #1110 test seam: override the Q5_K decode kernel for the v1-vs-v2
    /// differentials — `0` is the production shape table, `1` forces v1 and
    /// `2` forces v2 (full-superblock ids only). `#[cfg(test)]` keeps the
    /// atomic and the branch out of production builds.
    #[cfg(test)]
    pub(crate) fn set_q5k_kernel_force_for_test(mode: u8) {
        assert!(mode <= 2, "Q5_K kernel force mode {mode} out of range");
        Q5K_KERNEL_FORCE.store(mode, std::sync::atomic::Ordering::Relaxed);
    }
}
