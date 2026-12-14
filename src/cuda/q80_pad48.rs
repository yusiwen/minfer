//! #955 P0: the 48-byte padded Q8_0 weight block.
//!
//! The prefill Q8_0 GEMM's weight transport is limited by the block geometry: a GGUF
//! Q8_0 block is 34 bytes (`d` f16 + 32 int8 payload), so `34·j` is 2-mod-4 for odd `j`
//! and no `cp.async` size is legal for half the output rows (record 147). This module
//! defines the padded plane the panel kernel will consume:
//!
//! ```text
//! offset  0 .. 32   payload (32 signed int8, little-endian)
//! offset 32 .. 34   d (f16)
//! offset 34 .. 48   zero pad
//! ```
//!
//! Every block is 48 bytes — three 16-byte granules — so the payload, the block start
//! and one row-to-row stride are all 16-byte aligned, which is what `cp.async` and
//! `ldmatrix` need. The layout is a pure permutation of the raw plane: no value is
//! changed, which is why the bijection test below is the gate for the whole phase.

/// Bytes per padded block.
pub const BLOCK: usize = 48;
/// Payload bytes at the block's start (the 32 int8 weights).
pub const PAYLOAD: usize = 32;
/// The f16 scale's offset inside a padded block.
pub const D_OFFSET: usize = 32;
/// Bytes per block in the GGUF/raw plane.
pub const RAW_BLOCK: usize = 34;

/// Bytes of a padded plane holding an `[od][nb]`-block tensor.
pub fn plane_bytes(od: usize, nb: usize) -> usize {
    od * nb * BLOCK
}

/// Bytes of the same tensor in the raw 34-byte layout (the current device copy).
pub fn raw_bytes(od: usize, nb: usize) -> usize {
    od * nb * RAW_BLOCK
}

/// Offset of block `(j, c)` in the padded plane. The plane is **chunk-major**
/// (`[c][j]`), so one 32-k chunk's `od` blocks are contiguous — that is what makes a
/// panel load possible at all, and it matches the kernel's `(c·od + j)` indexing.
pub fn block_offset(j: usize, od: usize, c: usize) -> usize {
    (c * od + j) * BLOCK
}

/// Offset of block `(j, c)` in the raw plane.
pub fn raw_block_offset(j: usize, nb: usize, c: usize) -> usize {
    (j * nb + c) * RAW_BLOCK
}

/// Pack `raw` (an `[od][nb]` 34-byte-block tensor) into the padded plane.
///
/// Panics on a short input: a silent partial pack is exactly the class of bug the
/// bijection test exists to prevent.
pub fn pack(raw: &[u8], od: usize, nb: usize) -> Vec<u8> {
    assert_eq!(
        raw.len(),
        raw_bytes(od, nb),
        "q80_pad48::pack: raw plane is {} bytes, expected {} for {od}x{nb} blocks",
        raw.len(),
        raw_bytes(od, nb)
    );
    let mut out = vec![0u8; plane_bytes(od, nb)];
    for j in 0..od {
        for c in 0..nb {
            let s = raw_block_offset(j, nb, c);
            let d = block_offset(j, od, c);
            // The GGUF block is `d`(2) + payload(32); the padded block is
            // payload(32) + `d`(2) — so the two halves swap ends, they do not shift.
            out[d..d + PAYLOAD].copy_from_slice(&raw[s + 2..s + RAW_BLOCK]);
            out[d + D_OFFSET..d + D_OFFSET + 2].copy_from_slice(&raw[s..s + 2]);
        }
    }
    out
}

/// Inverse of [`pack`], for the round-trip half of the gate.
pub fn unpack(padded: &[u8], od: usize, nb: usize) -> Vec<u8> {
    assert_eq!(padded.len(), plane_bytes(od, nb));
    let mut out = vec![0u8; raw_bytes(od, nb)];
    for j in 0..od {
        for c in 0..nb {
            let s = block_offset(j, od, c);
            let d = raw_block_offset(j, nb, c);
            out[d + 2..d + RAW_BLOCK].copy_from_slice(&padded[s..s + PAYLOAD]);
            out[d..d + 2].copy_from_slice(&padded[s + D_OFFSET..s + D_OFFSET + 2]);
        }
    }
    out
}

#[cfg(test)]
mod tests;
