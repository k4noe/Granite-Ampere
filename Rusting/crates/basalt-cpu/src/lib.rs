//! Threaded CPU expert projections (the CPU expert tier).
//!
//! Reads the compressed expert blobs directly from the pack mapping or a RAM cache so an expert
//! that is not resident in VRAM never has to be copied over PCIe. Row-parallel via rayon.

use rayon::prelude::*;

const E2M1: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

#[inline(always)]
fn ue4m3_half(b: u8) -> f32 {
    let x = b & 0x7f;
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let e = (x >> 3) as u32;
    let m = (x & 7) as f32;
    if e == 0 {
        m * (1.0 / 1024.0)
    } else {
        (1.0 + m * 0.125) * f32::from_bits((e + 119) << 23)
    }
}

#[inline(always)]
fn ue8m0(b: u8) -> f32 {
    if b == 0xff {
        0.0
    } else if b == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((b as u32) << 23)
    }
}

const fn build_e4m3_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let x = i as u32;
        let sign = (x >> 7) & 1;
        let exp = (x >> 3) & 15;
        let m = x & 7;
        let mag = if exp == 15 && m == 7 {
            0.0f32
        } else if exp == 0 {
            (m as f32) * (1.0 / 512.0)
        } else {
            (1.0 + (m as f32) * 0.125) * f32::from_bits((exp + 120) << 23)
        };
        t[i] = if sign != 0 { -mag } else { mag };
        i += 1;
    }
    t
}
static E4M3_TABLE: [f32; 256] = build_e4m3_table();

#[inline(always)]
fn e4m3(x: u8) -> f32 {
    E4M3_TABLE[x as usize]
}

/// Dot of one NVFP4 row (packed in 36-byte blocks of 64 values) with `x`.
pub fn nvfp4_row_dot(row: &[u8], cols: usize, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let blocks = cols / 64;
    for b in 0..blocks {
        let blk = &row[b * 36..b * 36 + 36];
        let base = b * 64;
        for sub in 0..4 {
            let sc = ue4m3_half(blk[sub]);
            let off = 4 + sub * 8;
            let i0 = base + sub * 16;
            let mut a = 0.0f32;
            for j in 0..8 {
                let byte = blk[off + j];
                a += E2M1[(byte & 15) as usize] * x[i0 + j]
                    + E2M1[(byte >> 4) as usize] * x[i0 + j + 8];
            }
            acc += a * sc;
        }
    }
    acc
}

/// Dot of one MXFP8 row (132-byte blocks of 128 values: 4 E8M0 scales + 128 E4M3 codes) with `x`.
pub fn mxfp8_row_dot(row: &[u8], cols: usize, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let blocks = cols / 128;
    for b in 0..blocks {
        let blk = &row[b * 132..b * 132 + 132];
        let base = b * 128;
        for sub in 0..4 {
            let sc = ue8m0(blk[sub]);
            let codes = &blk[4 + sub * 32..4 + sub * 32 + 32];
            let xr = &x[base + sub * 32..base + sub * 32 + 32];
            let mut a = 0.0f32;
            for j in 0..32 {
                a += e4m3(codes[j]) * xr[j];
            }
            acc += a * sc;
        }
    }
    acc
}

/// Computes `out[r] = scale * row(row_off/row_bytes + r) . x` in parallel over rows.
pub fn nvfp4_matvec(
    blob: &[u8],
    row_off_bytes: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    scale: f32,
) {
    let row_bytes = (cols / 64) * 36;
    out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
        let at = row_off_bytes + r * row_bytes;
        *o = nvfp4_row_dot(&blob[at..at + row_bytes], cols, x) * scale;
    });
}

pub fn mxfp8_matvec(
    blob: &[u8],
    row_off_bytes: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    scale: f32,
) {
    let row_bytes = (cols / 128) * 132;
    out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
        let at = row_off_bytes + r * row_bytes;
        *o = mxfp8_row_dot(&blob[at..at + row_bytes], cols, x) * scale;
    });
}

/// Gate/up pass for a model-specific activation: `out[r]` gets the two dot products.
pub fn nvfp4_matvec_pair(
    blob: &[u8],
    off0: usize,
    off1: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
    scale0: f32,
    scale1: f32,
) {
    let row_bytes = (cols / 64) * 36;
    out0[..rows]
        .par_iter_mut()
        .zip(out1[..rows].par_iter_mut())
        .enumerate()
        .for_each(|(r, (a, b))| {
            let at0 = off0 + r * row_bytes;
            let at1 = off1 + r * row_bytes;
            *a = nvfp4_row_dot(&blob[at0..at0 + row_bytes], cols, x) * scale0;
            *b = nvfp4_row_dot(&blob[at1..at1 + row_bytes], cols, x) * scale1;
        });
}

pub fn mxfp8_matvec_pair(
    blob: &[u8],
    off0: usize,
    off1: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
    scale0: f32,
    scale1: f32,
) {
    let row_bytes = (cols / 128) * 132;
    out0[..rows]
        .par_iter_mut()
        .zip(out1[..rows].par_iter_mut())
        .enumerate()
        .for_each(|(r, (a, b))| {
            let at0 = off0 + r * row_bytes;
            let at1 = off1 + r * row_bytes;
            *a = mxfp8_row_dot(&blob[at0..at0 + row_bytes], cols, x) * scale0;
            *b = mxfp8_row_dot(&blob[at1..at1 + row_bytes], cols, x) * scale1;
        });
}


fn nvfp4_row_tree(row: &[u8], cols: usize, x: &[f32]) -> f32 {
    let mut sh = [0.0f32; 256];
    for i in 0..cols {
        let b = i >> 6;
        let within = i & 63;
        let sub = within >> 4;
        let j = within & 15;
        let bo = 4 + sub * 8 + (j & 7);
        let shift = if j < 8 { 0 } else { 4 };
        let blk = &row[b * 36..b * 36 + 36];
        let sc = ue4m3_half(blk[sub]);
        let code = (blk[bo] >> shift) & 15;
        let term = (E2M1[code as usize] * sc) * x[i];
        sh[i & 255] += term;
    }
    let mut s = 128usize;
    while s > 0 {
        for t in 0..s {
            sh[t] += sh[t + s];
        }
        s >>= 1;
    }
    sh[0]
}

/// Raw NVFP4 expert projection with the reference 256-thread block_sum reduction order
/// (no tail scale applied): `out[row] = block_sum_tree(row . x)`.
pub fn nvfp4_matvec_tree(
    blob: &[u8],
    row_off_bytes: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let row_bytes = (cols / 64) * 36;
    out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
        let at = row_off_bytes + r * row_bytes;
        *o = nvfp4_row_tree(&blob[at..at + row_bytes], cols, x);
    });
}

/// Raw gate/up pair with the reference block_sum reduction order (no tail scales applied).
pub fn nvfp4_matvec_pair_tree(
    blob: &[u8],
    off0: usize,
    off1: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let row_bytes = (cols / 64) * 36;
    out0[..rows]
        .par_iter_mut()
        .zip(out1[..rows].par_iter_mut())
        .enumerate()
        .for_each(|(r, (a, b))| {
            let at0 = off0 + r * row_bytes;
            let at1 = off1 + r * row_bytes;
            *a = nvfp4_row_tree(&blob[at0..at0 + row_bytes], cols, x);
            *b = nvfp4_row_tree(&blob[at1..at1 + row_bytes], cols, x);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_and_mxfp8_basic() {
        // one NVFP4 block: scale 0x40 is 1.0 in the NVFP4 UE4M3 scale format,
        // byte 0x21 => low nibble 1 (1.0), high nibble 2 (2.0)
        let mut row = vec![0u8; 36];
        row[0] = 0x40;
        row[4] = 0x21;
        let x = vec![1.0f32; 64];
        let d = nvfp4_row_dot(&row, 64, &x);
        assert!((d - 3.0).abs() < 1e-6, "{d}");
        // MXFP8 block: scale 127 -> 1.0, codes for 1.0 = 0x38
        let mut m = vec![0u8; 132];
        m[0] = 127;
        m[4] = 0x38;
        let x = vec![1.0f32; 128];
        assert!((mxfp8_row_dot(&m, 128, &x) - 1.0).abs() < 1e-6);
    }
}
