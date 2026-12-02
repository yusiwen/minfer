//! #884: the runtime `MMQ_KD` (staging depth) selector.
//!
//! The staging depth used to be one compile-time constant tuned on one box: `KD=8` measured faster than
//! `KD=4` on a *loaded* device, and the opposite on an idle one (record 129: +8.5% wall). This module
//! turns that constant into a rule the device answers:
//!
//! * the dynamic shared memory a staging depth needs is a pure formula (`smem_bytes`);
//! * the device's opt-in per-block cap is queried at init (`cuda_shared_per_block_optin`);
//! * the preference is **two resident blocks** — a second block hides the first block's staging latency
//!   instead of waiting behind it;
//! * `MMQ_KD` stays compiled in until the kernel is templated on it, so `warn_if_mismatched` names the
//!   gap loudly on any device where the compiled value is not the preferred one.
//!
//! Querying the cap and comparing is deliberately cheap and side-effect free: no device work, no
//! allocation, and the answer is stable for the life of the device.

/// Dynamic shared-memory bytes the MMQ tile needs at `kd` 32-element K-chunks staged per buffer.
///
/// Mirrors `mmq_dynamic_smem_bytes()` in `src/cuda/kernels/mmq_int8.cu` — the C side is the single
/// source of truth (it also feeds the opt-in call); this copy exists so the selection rule can be
/// unit-tested without a device. `mmq_config::tests` pins the two values against each other.
pub(crate) fn smem_bytes(kd: u32) -> usize {
    // (2*KD*BI*WS + 2*KD*BJ*WS + 2*KD*BI + 4*2*KD*BI) * 4, BI = BJ = 64, WS = 9
    const BI: usize = 64;
    const BJ: usize = 64;
    const WS: usize = 9;
    let kd = kd as usize;
    (2 * kd * (BI * WS) + 2 * kd * (BJ * WS) + 2 * kd * BI + 4 * 2 * kd * BI) * 4
}

/// The staging depth this device prefers, and whether it gets two resident blocks with it.
///
/// Rule: the largest `kd` whose tile fits **two** blocks per SM (that is the win record 129 measured),
/// falling back to the largest that fits one block at all. `candidates` is what the build offers —
/// today only the compiled `MMQ_KD`, once the kernel is templated on it, `[4, 8]`.
pub(crate) fn pick_kd(cap: usize, candidates: &[u32]) -> Option<(u32, bool)> {
    let two = candidates
        .iter()
        .copied()
        .filter(|&kd| 2 * smem_bytes(kd) <= cap)
        .max();
    if let Some(kd) = two {
        return Some((kd, true));
    }
    candidates
        .iter()
        .copied()
        .filter(|&kd| fits(cap, kd))
        .max()
        .map(|kd| (kd, false))
}

/// Whether the tile at `kd` fits the device's per-block opt-in cap at all.
pub(crate) fn fits(cap: usize, kd: u32) -> bool {
    smem_bytes(kd) <= cap
}

#[cfg(test)]
mod tests;
