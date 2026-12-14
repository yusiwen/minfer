//! #955 P0 gate: the padded plane is a bijection on the raw plane, so no byte is
//! dropped, duplicated or mis-addressed before any kernel consumes it.

use super::*;

fn seeded_raw(od: usize, nb: usize) -> Vec<u8> {
    // Deterministic, and every byte value distinct enough that a permutation error
    // shows up as a mismatch rather than as a coincidence.
    let mut s = 0x2545_F491_u32;
    (0..raw_bytes(od, nb))
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s & 0xFF) as u8
        })
        .collect()
}

#[test]
fn the_size_formula_is_48_bytes_per_block() {
    assert_eq!(BLOCK, 48);
    assert_eq!(plane_bytes(4, 3), 4 * 3 * 48);
    assert_eq!(raw_bytes(4, 3), 4 * 3 * 34);
    // The payload plus the scale is exactly the raw block: the pad is the only growth.
    assert_eq!(PAYLOAD + 2, RAW_BLOCK);
    assert!(
        BLOCK % 16 == 0,
        "every block must be a whole number of 16B granules"
    );
}

#[test]
fn every_payload_and_scale_byte_lands_exactly_once() {
    let (od, nb) = (5usize, 3usize);
    let raw = seeded_raw(od, nb);
    let padded = pack(&raw, od, nb);
    // Which padded byte holds which raw byte.
    let mut seen = vec![None::<usize>; raw.len()];
    for j in 0..od {
        for c in 0..nb {
            let s = raw_block_offset(j, nb, c);
            let d = block_offset(j, od, c);
            for t in 0..PAYLOAD {
                assert!(seen[s + t].is_none(), "raw byte {} mapped twice", s + t);
                seen[s + t] = Some(d + t);
                assert_eq!(padded[d + t], raw[s + t]);
            }
            for t in 0..2 {
                assert!(
                    seen[s + PAYLOAD + t].is_none(),
                    "scale byte {} mapped twice",
                    s + PAYLOAD + t
                );
                seen[s + PAYLOAD + t] = Some(d + D_OFFSET + t);
                assert_eq!(padded[d + D_OFFSET + t], raw[s + PAYLOAD + t]);
            }
        }
    }
    assert!(
        seen.iter().all(Option::is_some),
        "every raw byte must be placed"
    );
    // The pad is untouched: 14 bytes per block stay zero.
    let non_pad = (PAYLOAD + 2) * od * nb;
    let zeros = padded.iter().filter(|b| **b == 0).count();
    assert!(
        zeros >= padded.len() - non_pad,
        "{} zeros for {} pad bytes",
        zeros,
        padded.len() - non_pad
    );
}

#[test]
fn pack_then_unpack_is_the_identity_on_the_wire_bytes() {
    let (od, nb) = (7usize, 4usize);
    let raw = seeded_raw(od, nb);
    assert_eq!(unpack(&pack(&raw, od, nb), od, nb), raw);
}

#[test]
fn blocks_do_not_alias() {
    let (od, nb) = (3usize, 2usize);
    let mut offs: Vec<usize> = (0..od)
        .flat_map(|j| (0..nb).map(move |c| (j, c)))
        .map(|(j, c)| block_offset(j, od, c))
        .collect();
    offs.sort_unstable();
    offs.dedup();
    assert_eq!(offs.len(), od * nb);
    assert_eq!(offs.first().copied(), Some(0));
    assert_eq!(offs.last().copied(), Some(plane_bytes(od, nb) - BLOCK));
}

#[test]
fn a_short_input_is_refused_rather_than_partially_packed() {
    let raw = seeded_raw(2, 2);
    let r = std::panic::catch_unwind(|| pack(&raw[..raw.len() - 1], 2, 2));
    assert!(r.is_err(), "a truncated raw plane must not pack silently");
}
