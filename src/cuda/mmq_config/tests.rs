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
fn the_rule_maximises_resident_blocks_then_takes_the_largest_depth() {
    // GB10: 4 * 23 552 = 94 208 <= 101 376 fits depth 2 four times; depth 4 only twice.
    assert_eq!(pick_kd(GB10_CAP, &[2, 4, 8]), Some((2, 4)));
    // A 200 KB cap fits depth 4 four times (188 416), and 4 is the largest depth with four blocks.
    assert_eq!(pick_kd(200_000, &[2, 4, 8]), Some((4, 4)));
    // 48 KB: four blocks are impossible (94 208 > 48 000), two fit at depth 2 (47 104).
    assert_eq!(pick_kd(48_000, &[2, 4, 8]), Some((2, 2)));
    // 30 KB: only one block, at the shallowest depth (23 552).
    assert_eq!(pick_kd(30_000, &[2, 4, 8]), Some((2, 1)));
    // Below the smallest tile: no candidate at all.
    assert_eq!(pick_kd(10_000, &[2, 4, 8]), None);
}

#[test]
fn a_cap_below_the_smallest_tile_reports_no_candidate() {
    assert!(fits(GB10_CAP, 8) && fits(GB10_CAP, 4));
    assert!(!fits(40_000, 4), "47 104 B cannot fit a 40 KB cap");
}
