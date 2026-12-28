//! #1107 (record 209): `nt == 1` decode MMVQ shape-gate edges.
//!
//! The four decode shape gates were re-calibrated in #1107: Q8_0/Q5_K/Q6_K
//! thresholds are `CudaState::{Q80_DECODE_MIN_ID,Q5K,Q6K_DECODE_MIN_ODID}`,
//! and the Q4_K floor is device-tier resolved (`device_tier::decode_q4k_min_id`,
//! read here through `CudaState::q4k_decode_min_id()`). Dispatch and these
//! tests read the same values. Each gate is pinned from both sides:
//!
//! - a shape just **below** the floor must take the f32-activation kernel
//!   (its output matches the f32 reference, not the q8-activation one);
//! - a shape **above** the floor must take the MMVQ arm (its output matches the
//!   q8-activation reference; the f32 reference differs by the activation-round
//!   error, so the arm is identifiable from numerics alone);
//! - `nt 2–8` is unchanged by #1107: the Q8_0 id floor stays 2048 there, while
//!   Q4_K/Q6_K multi-token MMVQ still runs at shapes below the new `nt == 1`
//!   floor.
//!
//! The references implement the same dequant + `quantize_q8_0_pad40` math the
//! kernel applies, in f64 so the f32-kernel accumulation order is the only
//! source of error.

use super::*;

const Q8B: usize = 34;
const LCG_A: u64 = 6364136223846793005;
const LCG_C: u64 = 1442695040888963407;

fn next_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(LCG_A).wrapping_add(LCG_C);
    *s
}

/// Deterministic activations in [-1, 1) with magnified blocks (same shape class
/// as the mmvq parity tests). Fractional values make the q8 activation rounding
/// visible against the f32 reference.
pub(super) fn gen_xs(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let u = ((next_u64(&mut s) >> 33) as f64) / ((1u64 << 31) as f64) - 1.0;
            let mag = if (next_u64(&mut s) >> 60) & 7 == 0 {
                1e-5
            } else {
                3.0
            };
            (u as f32) * mag
        })
        .collect()
}

fn gen_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n).map(|_| (next_u64(&mut s) >> 33) as u8).collect()
}

fn f16_at(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// q8_0 activation reference mirroring `quantize_q8_0_pad40`: per 32-element
/// block `d = amax / 127` stored as f16, `q = round(x / d)` clamped to
/// [-128, 127], then dequantized as the kernel reads it.
pub(super) fn q8_ref(xs: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; xs.len()];
    for b in 0..xs.len() / 32 {
        let blk = &xs[b * 32..b * 32 + 32];
        let am = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = am / 127.0;
        let di = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d16 = half::f16::from_f32(d).to_f32();
        for j in 0..32 {
            let q = (blk[j] * di).round().clamp(-128.0, 127.0) as i8;
            out[b * 32 + j] = d16 * q as f32;
        }
    }
    out
}

fn k4_scale(q: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q80(wb: &[u8], od: usize, id: usize) -> Vec<f32> {
    let nb = id / 32;
    let mut out = vec![0f32; od * id];
    for r in 0..od {
        for b in 0..nb {
            let off = (r * nb + b) * Q8B;
            let d = f16_at(&wb[off..]);
            for j in 0..32 {
                out[r * id + b * 32 + j] = d * wb[off + 2 + j] as i8 as f32;
            }
        }
    }
    out
}

pub(super) fn dequant_q4k(wb: &[u8], od: usize, id: usize) -> Vec<f32> {
    let nbe = id.div_ceil(256);
    let mut out = vec![0f32; od * id];
    for r in 0..od {
        for ib in 0..nbe {
            let blk = &wb[(r * nbe + ib) * 144..];
            let d = f16_at(&blk[0..]);
            let dmin = f16_at(&blk[2..]);
            let mut scb = [0u8; 12];
            scb.copy_from_slice(&blk[4..16]);
            let qs = &blk[16..144];
            for j in 0..4 {
                let (s_lo, m_lo) = k4_scale(&scb, 2 * j);
                let (s_hi, m_hi) = k4_scale(&scb, 2 * j + 1);
                for l in 0..32 {
                    let b = qs[j * 32 + l];
                    let base = ib * 256 + j * 64;
                    if base + l < id {
                        out[r * id + base + l] =
                            (b & 0x0F) as f32 * d * s_lo as f32 - dmin * m_lo as f32;
                    }
                    if base + 32 + l < id {
                        out[r * id + base + 32 + l] =
                            (b >> 4) as f32 * d * s_hi as f32 - dmin * m_hi as f32;
                    }
                }
            }
        }
    }
    out
}

fn dequant_q5k(wb: &[u8], od: usize, id: usize) -> Vec<f32> {
    let nbe = id.div_ceil(256);
    let mut out = vec![0f32; od * id];
    for r in 0..od {
        for ib in 0..nbe {
            let blk = &wb[(r * nbe + ib) * 176..];
            let d = f16_at(&blk[0..]);
            let dmin = f16_at(&blk[2..]);
            let mut scb = [0u8; 12];
            scb.copy_from_slice(&blk[4..16]);
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            for e in 0..256usize {
                let pos = ib * 256 + e;
                if pos >= id {
                    break;
                }
                let s = e / 32;
                let l = e % 32;
                let (s8, m8) = k4_scale(&scb, s);
                let lo = (qs[(s >> 1) * 32 + l] >> (4 * (s & 1))) & 0xF;
                let hi = (qh[l] >> s) & 1;
                let u = (lo | (hi << 4)) as f32;
                out[r * id + pos] = u * d * s8 as f32 - dmin * m8 as f32;
            }
        }
    }
    out
}

pub(super) fn dequant_q6k(wb: &[u8], od: usize, id: usize) -> Vec<f32> {
    let nbe = id.div_ceil(256);
    let mut out = vec![0f32; od * id];
    for r in 0..od {
        for ib in 0..nbe {
            let blk = &wb[(r * nbe + ib) * 210..];
            let d = f16_at(&blk[208..]);
            for e in 0..256usize {
                let pos = ib * 256 + e;
                if pos >= id {
                    break;
                }
                let s = e / 16;
                let l = e % 16;
                let chunk = s / 8;
                let g = (s / 2) % 4;
                let is = s % 2;
                let qlb = blk[chunk * 64 + (g % 2) * 32 + is * 16 + l];
                let nib = if g < 2 { qlb & 0xF } else { qlb >> 4 };
                let qhb = blk[128 + chunk * 32 + is * 16 + l];
                let hi = (qhb >> (2 * g)) & 3;
                let q6 = nib | (hi << 4);
                out[r * id + pos] = d * (blk[192 + s] as i8 as f32) * (q6 as f32 - 32.0);
            }
        }
    }
    out
}

fn gen_q80(od: usize, id: usize, seed: u64) -> Vec<u8> {
    let nb = id / 32;
    let mut w = Vec::with_capacity(od * nb * Q8B);
    for r in 0..od {
        for b in 0..nb {
            let d = 0.02f32 + 0.003 * ((r * 5 + b) % 7) as f32;
            w.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            w.extend_from_slice(&gen_bytes(32, seed ^ (r * 137 + b) as u64));
        }
    }
    w
}

/// Q5_0 raw blocks: 22 B = f16 d + u32 qh + 16 nibble bytes. The qh high-bit
/// layout matches the kernel/CPU decoder: bit j ↔ low-nibble element j, bit
/// j+16 ↔ high-nibble element j+16 (value 0..31).
pub(super) fn gen_q5_0(od: usize, id: usize, seed: u64) -> Vec<u8> {
    let nb = id / 32;
    let mut w = Vec::with_capacity(od * nb * 22);
    let mut s = seed;
    for r in 0..od {
        for b in 0..nb {
            let d = 0.02f32 + 0.003 * ((r * 5 + b) % 7) as f32;
            w.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            let mut qh = 0u32;
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let u_lo = (next_u64(&mut s) >> 32) as u32 % 32;
                let u_hi = (next_u64(&mut s) >> 32) as u32 % 32;
                qs[j] = ((u_lo & 0xF) | ((u_hi & 0xF) << 4)) as u8;
                qh |= ((u_lo >> 4) & 1) << j;
                qh |= ((u_hi >> 4) & 1) << (j + 16);
            }
            w.extend_from_slice(&qh.to_le_bytes());
            w.extend_from_slice(&qs);
        }
    }
    w
}

/// Independent Q5_0 dequant: d * (nibble + 16*high_bit - 16).
pub(super) fn dequant_q5_0(wb: &[u8], od: usize, id: usize) -> Vec<f32> {
    let nb = id / 32;
    let mut out = vec![0f32; od * id];
    for r in 0..od {
        for b in 0..nb {
            let off = (r * nb + b) * 22;
            let d = f16_at(&wb[off..]);
            let qh = u32::from_le_bytes([wb[off + 2], wb[off + 3], wb[off + 4], wb[off + 5]]);
            let qs = &wb[off + 6..off + 22];
            for j in 0..16 {
                let lo = (qs[j] & 0xF) as f32 + 16.0 * ((qh >> j) & 1) as f32 - 16.0;
                let hi = (qs[j] >> 4) as f32 + 16.0 * ((qh >> (j + 16)) & 1) as f32 - 16.0;
                out[r * id + b * 32 + j] = d * lo;
                out[r * id + b * 32 + 16 + j] = d * hi;
            }
        }
    }
    out
}

pub(super) fn gen_q4k(od: usize, id: usize, seed: u64) -> Vec<u8> {
    let nbe = id.div_ceil(256);
    let mut w = Vec::new();
    for r in 0..od {
        for ib in 0..nbe {
            let d = 0.031f32 + 0.005 * ((r * 7 + ib * 3) % 5) as f32;
            let dmin = 0.002f32 + 0.001 * ((r * 3 + ib) % 4) as f32;
            w.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            w.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
            let scb: Vec<u8> = (0..12)
                .map(|j| ((r * 31 + j * 17 + ib * 5) % 256) as u8)
                .collect();
            w.extend_from_slice(&scb);
            w.extend_from_slice(&gen_bytes(128, seed ^ (r * 131 + ib) as u64));
        }
    }
    w
}

pub(super) fn gen_q5k(od: usize, id: usize, seed: u64) -> Vec<u8> {
    let nbe = id.div_ceil(256);
    let mut w = Vec::new();
    for r in 0..od {
        for ib in 0..nbe {
            let d = 0.031f32 + 0.005 * ((r * 7 + ib * 3) % 5) as f32;
            let dmin = 0.002f32 + 0.001 * ((r * 3 + ib) % 4) as f32;
            w.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            w.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
            let scb: Vec<u8> = (0..12)
                .map(|j| ((r * 131 + j * 29 + ib * 7) % 256) as u8)
                .collect();
            w.extend_from_slice(&scb);
            w.extend_from_slice(&gen_bytes(160, seed ^ (r * 137 + ib) as u64));
        }
    }
    w
}

pub(super) fn gen_q6k(od: usize, id: usize, seed: u64) -> Vec<u8> {
    let nbe = id.div_ceil(256);
    let mut w = Vec::new();
    for r in 0..od {
        for ib in 0..nbe {
            let d = 0.027f32 + 0.004 * ((r * 11 + ib * 7) % 6) as f32;
            w.extend_from_slice(&gen_bytes(208, seed ^ (r * 139 + ib) as u64));
            w.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        }
    }
    w
}

pub(super) fn dot_ref(wd: &[f32], acts: &[f32], od: usize, id: usize) -> Vec<f32> {
    let mut out = vec![0f32; od];
    for r in 0..od {
        let mut acc = 0f64;
        for i in 0..id {
            acc += wd[r * id + i] as f64 * acts[i] as f64;
        }
        out[r] = acc as f32;
    }
    out
}

/// One graph matmul at (od, id, nt) over fresh registered weights.
#[allow(clippy::too_many_arguments)]
pub(super) fn graph_mmvq(
    cb: &mut CudaBackend,
    name: &str,
    tt: TensorType,
    wb: &[u8],
    od: usize,
    id: usize,
    nt: usize,
    padded_q6k: bool,
    xs: &[f32],
) -> Vec<f32> {
    let mut wt = Tensor::from_data(tt, &[id as i64, od as i64, 1, 1], wb.to_vec());
    wt.name = name.to_string();
    if tt == TensorType::Q6_K && padded_q6k {
        cb.state.register_weight_q6k_padded(name, wb, od, id);
    } else {
        cb.state.register_weight(name, wb);
    }
    let mut b = GraphBuilder::new();
    let x = b.input("x", [id, nt, 1, 1], DType::F32);
    let m = b.matmul(x, &wt, None);
    b.output(m);
    let g = b.build();
    let xb = cb.alloc_buffer(id * nt);
    cb.write_host(xb, xs).unwrap();
    let ob = cb.alloc_buffer(od * nt);
    cb.exec_ids(&g.nodes[m], &[xb], ob, None).unwrap();
    cb.copy_to_host(ob).unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .fold(0f64, f64::max)
}

/// Returns (err vs f32 ref, err vs q8 ref, f32-vs-q8 separation), all relative
/// to the largest f32-reference magnitude.
pub(super) fn rel_errors(got: &[f32], wf: &[f32], wq: &[f32]) -> (f64, f64, f64) {
    let scale = wf.iter().fold(1e-9f64, |m, v| m.max((*v as f64).abs()));
    (
        max_diff(got, wf) / scale,
        max_diff(got, wq) / scale,
        max_diff(wf, wq) / scale,
    )
}

/// A shape below the floor runs the f32-activation kernel.
pub(super) fn assert_f32_arm(name: &str, got: &[f32], wf: &[f32], wq: &[f32]) {
    let (ef, eq, sep) = rel_errors(got, wf, wq);
    println!("[gate] {name}: arm=f32 err_f32={ef:.3e} err_q8={eq:.3e} separation={sep:.3e}");
    assert!(
        sep > 1e-4,
        "{name}: f32 and q8 references are not separated ({sep:.3e}); the arm cannot be identified"
    );
    assert!(
        ef <= sep * 0.2,
        "{name}: expected the f32 arm (err vs f32 ref {ef:.3e}, separation {sep:.3e})"
    );
    assert!(
        eq >= sep * 0.5,
        "{name}: got is unexpectedly close to the q8 reference (err {eq:.3e}, separation {sep:.3e})"
    );
}

/// A shape above the floor runs the MMVQ arm (q8 activations + dp4a).
pub(super) fn assert_mmvq_arm(name: &str, got: &[f32], wf: &[f32], wq: &[f32]) {
    let (ef, eq, sep) = rel_errors(got, wf, wq);
    println!("[gate] {name}: arm=mmvq err_f32={ef:.3e} err_q8={eq:.3e} separation={sep:.3e}");
    assert!(
        sep > 1e-4,
        "{name}: f32 and q8 references are not separated ({sep:.3e}); the arm cannot be identified"
    );
    assert!(
        eq <= sep * 0.2,
        "{name}: expected the MMVQ arm (err vs q8 ref {eq:.3e}, separation {sep:.3e})"
    );
    assert!(
        ef >= sep * 0.5,
        "{name}: got is unexpectedly close to the f32 reference (err {ef:.3e}, separation {sep:.3e})"
    );
}

fn odid_above_below(floor: usize, id: usize) -> (usize, usize) {
    let above = floor.div_ceil(id);
    (above, above - 1)
}

#[test]
fn cuda_decode_mmvq_shape_gates() {
    let Some(mut cb) = pool() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let _guard = crate::cuda::CudaState::model_load_guard();

    // Pin the measured floor literals: the arms below read the constants (so a
    // constant mutation would move both probe ids with it), and these keep the
    // values themselves from drifting silently. Q4_K's floor is pinned by
    // `device_tier::tests::resolves_exact_rows`.
    assert_eq!(crate::cuda::CudaState::Q80_DECODE_MIN_ID, 256);
    assert_eq!(crate::cuda::CudaState::Q50_DECODE_MIN_ID, 256);
    assert_eq!(crate::cuda::CudaState::Q50_R8_MAX_ID, 1024);
    assert_eq!(crate::cuda::CudaState::Q50_MULTI_DECODE_MIN_ID, 2048);
    assert_eq!(crate::cuda::CudaState::Q5K_DECODE_MIN_ODID, 100_000);
    assert_eq!(crate::cuda::CudaState::Q6K_DECODE_MIN_ODID, 100_000);
    assert_eq!(crate::cuda::CudaState::Q4K_R8_MAX_ID, 1024);
    assert_eq!(crate::cuda::CudaState::Q4K_R8_MIN_OD, 2048);
    assert_eq!(crate::cuda::CudaState::Q6K_BLOCK64_MAX_ID, 1024);
    assert_eq!(crate::cuda::CudaState::Q6K_BLOCK128_MAX_ID, 3072);
    assert_eq!(crate::cuda::CudaState::Q5K_V1_MAX_ID, 8192);

    // ── Q8_0: nt == 1 id floor (256) ───────────────────────────────────
    {
        let id_above = crate::cuda::CudaState::Q80_DECODE_MIN_ID;
        let id_below = id_above - 32; // still a multiple of 32
        let od = 64usize;
        for (tag, id, mmvq) in [("below", id_below, false), ("above", id_above, true)] {
            let name = format!("gate_q80_{tag}");
            let wb = gen_q80(od, id, 0x8011 + id as u64);
            let xs = gen_xs(id, 0xA0 + id as u64);
            let got = graph_mmvq(&mut cb, &name, TensorType::Q8_0, &wb, od, id, 1, false, &xs);
            let wd = dequant_q80(&wb, od, id);
            let wf = dot_ref(&wd, &xs, od, id);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id);
            let label = format!("q8_0 nt=1 id={id} (floor {id_above})");
            if mmvq {
                assert_mmvq_arm(&label, &got, &wf, &wq);
            } else {
                assert_f32_arm(&label, &got, &wf, &wq);
            }
        }

        // nt 2–8 was deliberately left at the old 2048 floor (#1107): a
        // multi-token Q8_0 matmul at id 1024 must still take the f32 arm.
        let (id, nt) = (1024usize, 3usize);
        let name = "gate_q80_nt3_id1024";
        let wb = gen_q80(od, id, 0x8022);
        let xs = gen_xs(id * nt, 0xB0);
        let got = graph_mmvq(&mut cb, name, TensorType::Q8_0, &wb, od, id, nt, false, &xs);
        let wd = dequant_q80(&wb, od, id);
        let mut wf = Vec::with_capacity(od * nt);
        let mut wq = Vec::with_capacity(od * nt);
        for t in 0..nt {
            let x = &xs[t * id..(t + 1) * id];
            wf.extend(dot_ref(&wd, x, od, id));
            wq.extend(dot_ref(&wd, &q8_ref(x), od, id));
        }
        assert_f32_arm("q8_0 nt=3 id=1024 (nt 2–8 floor unchanged)", &got, &wf, &wq);
    }

    // ── Q5_0: nt == 1 id floor (256); nt 2–8 multi floor (2048) ────────
    {
        let id_above = crate::cuda::CudaState::Q50_DECODE_MIN_ID;
        let id_below = id_above - 128;
        let od = 64usize;
        for (tag, id, mmvq) in [("below", id_below, false), ("above", id_above, true)] {
            let name = format!("gate_q50_{tag}");
            let wb = gen_q5_0(od, id, 0x5011 + id as u64);
            let xs = gen_xs(id, 0xA5 + id as u64);
            let got = graph_mmvq(&mut cb, &name, TensorType::Q5_0, &wb, od, id, 1, false, &xs);
            let wd = dequant_q5_0(&wb, od, id);
            let wf = dot_ref(&wd, &xs, od, id);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id);
            let label = format!("q5_0 nt=1 id={id} (floor {id_above})");
            if mmvq {
                assert_mmvq_arm(&label, &got, &wf, &wq);
            } else {
                assert_f32_arm(&label, &got, &wf, &wq);
            }
        }

        // A real 0.5B Q5_0 shape above the floor (attn_k / attn_q class).
        {
            let (od, id) = (128usize, 896usize);
            let name = "gate_q50_real_attn_k";
            let wb = gen_q5_0(od, id, 0x5012);
            let xs = gen_xs(id, 0xA6);
            let got = graph_mmvq(&mut cb, name, TensorType::Q5_0, &wb, od, id, 1, false, &xs);
            let wd = dequant_q5_0(&wb, od, id);
            let wf = dot_ref(&wd, &xs, od, id);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id);
            assert_mmvq_arm("q5_0 nt=1 od=128 id=896 (0.5B shape)", &got, &wf, &wq);
        }
        // The r8 upper edge: id 1024 is the 0.6B hidden width (nb = 32, all
        // 32 lanes of each warp active).
        {
            let (od, id) = (128usize, 1024usize);
            let name = "gate_q50_r8_edge_1024";
            let wb = gen_q5_0(od, id, 0x5013);
            let xs = gen_xs(id, 0xA7);
            let got = graph_mmvq(&mut cb, name, TensorType::Q5_0, &wb, od, id, 1, false, &xs);
            let wd = dequant_q5_0(&wb, od, id);
            let wf = dot_ref(&wd, &xs, od, id);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id);
            assert_mmvq_arm("q5_0 nt=1 od=128 id=1024 (r8 edge)", &got, &wf, &wq);
        }

        // nt 2–8 mirrors Q8_0's 2048 floor: id 1024 stays f32; id 2048 takes
        // the bitwise-consistent multi-token MMVQ arm.
        for (tag, id, nt, mmvq) in [
            ("below", 1024usize, 3usize, false),
            ("above", 2048usize, 3usize, true),
        ] {
            let od = 32usize;
            let name = format!("gate_q50_nt3_{tag}");
            let wb = gen_q5_0(od, id, 0x5021 + id as u64);
            let xs = gen_xs(id * nt, 0xB3 + id as u64);
            let got = graph_mmvq(
                &mut cb,
                &name,
                TensorType::Q5_0,
                &wb,
                od,
                id,
                nt,
                false,
                &xs,
            );
            let wd = dequant_q5_0(&wb, od, id);
            let mut wf = Vec::with_capacity(od * nt);
            let mut wq = Vec::with_capacity(od * nt);
            for t in 0..nt {
                let x = &xs[t * id..(t + 1) * id];
                wf.extend(dot_ref(&wd, x, od, id));
                wq.extend(dot_ref(&wd, &q8_ref(x), od, id));
            }
            let label = format!("q5_0 nt=3 id={id} (multi floor {})", 2048);
            if mmvq {
                assert_mmvq_arm(&label, &got, &wf, &wq);
            } else {
                assert_f32_arm(&label, &got, &wf, &wq);
            }
        }
    }

    // ── Q4_K: nt == 1 id floor (device-tier aware: 256 GB10 / 2048 A2000) ──
    {
        // #1107: the Q4_K floor is device-tier aware — 256 on the measured
        // GB10 row, the 8e 2048 on A2000/other tiers (the gate-edge test runs
        // on both boxes, so read the resolved value instead of a literal).
        let id_above = cb.state.q4k_decode_min_id();
        let od = 64usize;

        // Above-floor arm: always runs MMVQ and must match the q8 reference.
        {
            let name = "gate_q4k_above";
            let wb = gen_q4k(od, id_above, 0x4011 + id_above as u64);
            let xs = gen_xs(id_above, 0xA1 + id_above as u64);
            let got = graph_mmvq(
                &mut cb,
                name,
                TensorType::Q4_K,
                &wb,
                od,
                id_above,
                1,
                false,
                &xs,
            );
            let wd = dequant_q4k(&wb, od, id_above);
            let wf = dot_ref(&wd, &xs, od, id_above);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id_above);
            assert_mmvq_arm(
                &format!("q4_K nt=1 id={id_above} (floor {id_above})"),
                &got,
                &wf,
                &wq,
            );
        }

        // Below-floor arm: a full 256-element super-block id where one exists
        // below the floor (A2000-class floor 2048 -> 1792). On GB10 the floor
        // is 256, so every id below it is a partial super-block; #1124 gave the
        // f32 q4_K kernel its partial-superblock tail masks, and the partial-id
        // below-gate f32 arm is covered by `kq_tail.rs` (192/224 on GB10, all
        // four ids on A2000). Keep this gate test's arm on the full-block id.
        if id_above >= 512 {
            let id_below = id_above - 256;
            let name = "gate_q4k_below";
            let wb = gen_q4k(od, id_below, 0x4012);
            let xs = gen_xs(id_below, 0xA2);
            let got = graph_mmvq(
                &mut cb,
                name,
                TensorType::Q4_K,
                &wb,
                od,
                id_below,
                1,
                false,
                &xs,
            );
            let wd = dequant_q4k(&wb, od, id_below);
            let wf = dot_ref(&wd, &xs, od, id_below);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id_below);
            assert_f32_arm(
                &format!("q4_K nt=1 id={id_below} (floor {id_above})"),
                &got,
                &wf,
                &wq,
            );
        } else {
            assert_eq!(
                id_above, 256,
                "GB10-class Q4_K floor is the smallest full 256-element super-block"
            );
        }

        // Partial-tail above-floor arm: id = floor + 32 (GB10 288; A2000
        // 2080), a 32-element tail on top of full super-blocks. Every real
        // benchmark shape is a multiple of 256, but the arms claim
        // `id % 32 == 0`; MMVQ must still match the q8 reference on the tail.
        {
            let id_p = id_above + 32;
            let name = "gate_q4k_tail";
            let wb = gen_q4k(od, id_p, 0x4013 + id_above as u64);
            let xs = gen_xs(id_p, 0xA3 + id_above as u64);
            let got = graph_mmvq(
                &mut cb,
                name,
                TensorType::Q4_K,
                &wb,
                od,
                id_p,
                1,
                false,
                &xs,
            );
            let wd = dequant_q4k(&wb, od, id_p);
            let wf = dot_ref(&wd, &xs, od, id_p);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id_p);
            assert_mmvq_arm(
                &format!("q4_K nt=1 id={id_p} (partial 32-tail above floor {id_above})"),
                &got,
                &wf,
                &wq,
            );
        }

        // nt 2–8 already ran multi-token MMVQ at any id % 32 == 0 and is
        // untouched by #1107: id 1024 takes the q8 arm at nt = 3.
        let (id, nt) = (1024usize, 3usize);
        let name = "gate_q4k_nt3_id1024";
        let wb = gen_q4k(od, id, 0x4022);
        let xs = gen_xs(id * nt, 0xB1);
        let got = graph_mmvq(&mut cb, name, TensorType::Q4_K, &wb, od, id, nt, false, &xs);
        let wd = dequant_q4k(&wb, od, id);
        let mut wq = Vec::with_capacity(od * nt);
        for t in 0..nt {
            wq.extend(dot_ref(&wd, &q8_ref(&xs[t * id..(t + 1) * id]), od, id));
        }
        let wf = {
            let mut v = Vec::with_capacity(od * nt);
            for t in 0..nt {
                v.extend(dot_ref(&wd, &xs[t * id..(t + 1) * id], od, id));
            }
            v
        };
        assert_mmvq_arm(
            "q4_K nt=3 id=1024 (multi-token MMVQ unchanged)",
            &got,
            &wf,
            &wq,
        );
    }

    // ── Q5_K: nt == 1 od*id floor (100_000) ────────────────────────────
    {
        let (od_above, od_below) =
            odid_above_below(crate::cuda::CudaState::Q5K_DECODE_MIN_ODID, 256usize);
        let id = 256usize;
        for (tag, od, mmvq) in [("below", od_below, false), ("above", od_above, true)] {
            let name = format!("gate_q5k_{tag}");
            let wb = gen_q5k(od, id, 0x5011 + od as u64);
            let xs = gen_xs(id, 0xA2 + od as u64);
            let got = graph_mmvq(&mut cb, &name, TensorType::Q5_K, &wb, od, id, 1, false, &xs);
            let wd = dequant_q5k(&wb, od, id);
            let wf = dot_ref(&wd, &xs, od, id);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id);
            let label = format!(
                "q5_K nt=1 od={od} id={id} (od*id={} vs floor 100_000)",
                od * id
            );
            if mmvq {
                assert_mmvq_arm(&label, &got, &wf, &wq);
            } else {
                assert_f32_arm(&label, &got, &wf, &wq);
            }
        }

        // Partial-tail above-floor arm: id 288 = 256 + 32 (9 × 32), od 384
        // → od*id 110_592. The arm claims id % 32 == 0; check the tail.
        {
            let (od_p, id_p) = (384usize, 288usize);
            let name = "gate_q5k_tail";
            let wb = gen_q5k(od_p, id_p, 0x5012);
            let xs = gen_xs(id_p, 0xA4);
            let got = graph_mmvq(
                &mut cb,
                name,
                TensorType::Q5_K,
                &wb,
                od_p,
                id_p,
                1,
                false,
                &xs,
            );
            let wd = dequant_q5k(&wb, od_p, id_p);
            let wf = dot_ref(&wd, &xs, od_p, id_p);
            let wq = dot_ref(&wd, &q8_ref(&xs), od_p, id_p);
            assert_mmvq_arm(
                &format!(
                    "q5_K nt=1 od={od_p} id={id_p} (partial 32-tail, od*id={})",
                    od_p * id_p
                ),
                &got,
                &wf,
                &wq,
            );
        }
    }

    // ── Q6_K: nt == 1 od*id floor (100_000) ────────────────────────────
    {
        let (od_above, od_below) =
            odid_above_below(crate::cuda::CudaState::Q6K_DECODE_MIN_ODID, 256usize);
        let id = 256usize;
        for (tag, od, mmvq) in [("below", od_below, false), ("above", od_above, true)] {
            let name = format!("gate_q6k_{tag}");
            let wb = gen_q6k(od, id, 0x6011 + od as u64);
            let xs = gen_xs(id, 0xA3 + od as u64);
            let got = graph_mmvq(&mut cb, &name, TensorType::Q6_K, &wb, od, id, 1, true, &xs);
            let wd = dequant_q6k(&wb, od, id);
            let wf = dot_ref(&wd, &xs, od, id);
            let wq = dot_ref(&wd, &q8_ref(&xs), od, id);
            let label = format!(
                "q6_K nt=1 od={od} id={id} (od*id={} vs floor 100_000)",
                od * id
            );
            if mmvq {
                assert_mmvq_arm(&label, &got, &wf, &wq);
            } else {
                assert_f32_arm(&label, &got, &wf, &wq);
            }
        }

        // Partial-tail above-floor arm: id 288 = 256 + 32, od 384 → od*id
        // 110_592; padded registration repacks the partial second super-block.
        {
            let (od_p, id_p) = (384usize, 288usize);
            let name = "gate_q6k_tail";
            let wb = gen_q6k(od_p, id_p, 0x6012);
            let xs = gen_xs(id_p, 0xA5);
            let got = graph_mmvq(
                &mut cb,
                name,
                TensorType::Q6_K,
                &wb,
                od_p,
                id_p,
                1,
                true,
                &xs,
            );
            let wd = dequant_q6k(&wb, od_p, id_p);
            let wf = dot_ref(&wd, &xs, od_p, id_p);
            let wq = dot_ref(&wd, &q8_ref(&xs), od_p, id_p);
            assert_mmvq_arm(
                &format!(
                    "q6_K nt=1 od={od_p} id={id_p} (partial 32-tail, od*id={})",
                    od_p * id_p
                ),
                &got,
                &wf,
                &wq,
            );
        }

        // nt 2–8 has no shape floor for Q6_K (only nt == 1 does): a shape below
        // the nt == 1 floor still takes multi-token MMVQ at nt = 3.
        let (od, id, nt) = (32usize, 256usize, 3usize);
        let name = "gate_q6k_nt3_small";
        let wb = gen_q6k(od, id, 0x6022);
        let xs = gen_xs(id * nt, 0xB2);
        let got = graph_mmvq(&mut cb, name, TensorType::Q6_K, &wb, od, id, nt, true, &xs);
        let wd = dequant_q6k(&wb, od, id);
        let mut wf = Vec::with_capacity(od * nt);
        let mut wq = Vec::with_capacity(od * nt);
        for t in 0..nt {
            let x = &xs[t * id..(t + 1) * id];
            wf.extend(dot_ref(&wd, x, od, id));
            wq.extend(dot_ref(&wd, &q8_ref(x), od, id));
        }
        assert_mmvq_arm(
            "q6_K nt=3 od=32 id=256 (nt 2–8 has no floor)",
            &got,
            &wf,
            &wq,
        );
    }
}
