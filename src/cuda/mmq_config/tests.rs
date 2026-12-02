//! `#[cfg(test)] mod tests` for `src/cuda/mmq_config.rs` — extracted per the source-layout rule.
use super::*;

/// GB10's opt-in cap, the value every #882 measurement was taken against.
const GB10_CAP: usize = 101_376;

#[test]
fn smem_bytes_matches_the_kernel_formula() {
    // Pins the two values record 129 quotes (and the C formula they come from).
    assert_eq!(smem_bytes(4), 47_104);
    assert_eq!(smem_bytes(8), 94_208);
}

#[test]
fn the_two_block_rule_prefers_the_larger_depth_that_still_fits_twice() {
    // GB10: 2 * 47 104 = 94 208 <= 101 376, so 4 is the largest depth with two blocks.
    assert_eq!(pick_kd(GB10_CAP, &[4, 8]), Some((4, true)));
    // A 200 KB cap would fit 8 twice — the rule follows the resource, not the box.
    assert_eq!(pick_kd(200_000, &[4, 8]), Some((8, true)));
    // A 48 KB cap cannot fit 4 twice (94 208 > 48 000) but fits it once.
    assert_eq!(pick_kd(48_000, &[4, 8]), Some((4, false)));
    // Below the smallest tile: no candidate at all.
    assert_eq!(pick_kd(10_000, &[4, 8]), None);
}

#[test]
fn a_cap_below_the_smallest_tile_reports_no_candidate() {
    assert!(fits(GB10_CAP, 8) && fits(GB10_CAP, 4));
    assert!(!fits(40_000, 4), "47 104 B cannot fit a 40 KB cap");
}
