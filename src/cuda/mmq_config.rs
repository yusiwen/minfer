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

/// The staging depth this device prefers, and how many blocks per SM it gets with it.
///
/// Rule: **maximise resident blocks** (up to four — the curve flattens there: records 129 and 131
/// measured one, two and four resident blocks at 9.5 k, 10.3 k and 10.6 k tok/s), then take the largest
/// depth at that block count. `candidates` is what the build instantiates (`[2, 4, 8]`).
pub(crate) fn pick_kd(cap: usize, candidates: &[u32]) -> Option<(u32, u32)> {
    for target in [4u32, 2, 1] {
        let best = candidates
            .iter()
            .copied()
            .filter(|&kd| (target as usize) * smem_bytes(kd) <= cap)
            .max();
        if let Some(kd) = best {
            return Some((kd, target));
        }
    }
    None
}

/// Whether the tile at `kd` fits the device's per-block opt-in cap at all.
pub(crate) fn fits(cap: usize, kd: u32) -> bool {
    smem_bytes(kd) <= cap
}

#[cfg(test)]
mod tests;
