//! The ggml affine quants, transcribed from `include/basalt/artifact/dequant.hpp`.
//!
//! These are the reference dequantisers for the formats the packs store in GGUF tensors: Q2_0,
//! Q8_0, Q4_0, Q5_0, Q5_1, IQ4_NL and the k-quants Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS. Every function
//! consumes a whole block (or super-block) and writes the values in ggml's order.

use crate::f16_to_f32;

fn read_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    f16_to_f32(read_u16(b, at))
}

// ---- Q2_0: 64 elements in 18 bytes ----

/// The values per Q2_0 block.
pub const Q2_0_BLOCK_ELEMS: usize = 64;
/// The bytes per Q2_0 block: 2-byte f16 scale + 16 code bytes.
pub const Q2_0_BLOCK_BYTES: usize = 18;

/// Decodes one Q2_0 block: four 2-bit codes per byte, LSB first, symbol `code - 1`.
#[inline]
pub fn dequantize_q2_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q2_0_BLOCK_BYTES);
    debug_assert!(out.len() >= Q2_0_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let qs = &block[2..];
    for j in 0..Q2_0_BLOCK_ELEMS {
        let code = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        out[j] = (code as i32 - 1) as f32 * d;
    }
}

// ---- Q8_0: 32 elements in 34 bytes ----

/// The values per Q8_0 block.
pub const Q8_0_BLOCK_ELEMS: usize = 32;
/// The bytes per Q8_0 block: 2-byte f16 scale + 32 int8 codes.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Decodes one Q8_0 block of 32 values. `out` must hold 32 values.
#[inline]
pub fn dequantize_q8_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q8_0_BLOCK_BYTES);
    debug_assert!(out.len() >= Q8_0_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    for j in 0..Q8_0_BLOCK_ELEMS {
        out[j] = d * (block[2 + j] as i8) as f32;
    }
}

// ---- Q4_0: 32 elements in 18 bytes ----

pub const Q4_0_BLOCK_ELEMS: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Decodes one Q4_0 block: low nibble element `j`, high nibble element `j + 16`, minus 8.
#[inline]
pub fn dequantize_q4_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q4_0_BLOCK_BYTES);
    debug_assert!(out.len() >= Q4_0_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let qs = &block[2..];
    for j in 0..16 {
        out[j] = ((qs[j] & 0x0f) as i32 - 8) as f32 * d;
        out[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
    }
}

// ---- Q5_0: 32 elements in 22 bytes ----

pub const Q5_0_BLOCK_ELEMS: usize = 32;
pub const Q5_0_BLOCK_BYTES: usize = 22;

/// Decodes one Q5_0 block: Q4_0's split-half nibbles plus the 32 high bits in `qh`.
#[inline]
pub fn dequantize_q5_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q5_0_BLOCK_BYTES);
    debug_assert!(out.len() >= Q5_0_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let qh = &block[2..6];
    let qs = &block[6..22];
    let h = u32::from_le_bytes([qh[0], qh[1], qh[2], qh[3]]);
    for j in 0..16 {
        let x0 = (qs[j] & 0x0f) as i32 | (((h >> j) & 1) as i32) << 4;
        let x1 = (qs[j] >> 4) as i32 | (((h >> (j + 16)) & 1) as i32) << 4;
        out[j] = (x0 - 16) as f32 * d;
        out[j + 16] = (x1 - 16) as f32 * d;
    }
}

// ---- Q5_1: 32 elements in 24 bytes ----

pub const Q5_1_BLOCK_ELEMS: usize = 32;
pub const Q5_1_BLOCK_BYTES: usize = 24;

/// Decodes one Q5_1 block: asymmetric, `d * code + m`, no offset.
#[inline]
pub fn dequantize_q5_1_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q5_1_BLOCK_BYTES);
    debug_assert!(out.len() >= Q5_1_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let m = f16_at(block, 2);
    let qh = &block[4..8];
    let qs = &block[8..24];
    let h = u32::from_le_bytes([qh[0], qh[1], qh[2], qh[3]]);
    for j in 0..16 {
        let x0 = (qs[j] & 0x0f) as i32 | (((h >> j) & 1) as i32) << 4;
        let x1 = (qs[j] >> 4) as i32 | (((h >> (j + 16)) & 1) as i32) << 4;
        out[j] = x0 as f32 * d + m;
        out[j + 16] = x1 as f32 * d + m;
    }
}

// ---- IQ4_NL: 32 elements in 18 bytes ----

/// The quantised planes of an `iq4_nl` row: 32 values in 18 bytes.
///
/// The n-gram (PLE) table is stored this way, and it is most of a Qwen4 pack's bytes.
pub const IQ4_NL_BLOCK_ELEMS: usize = 32;
/// 2-byte f16 scale + 16 packed code bytes.
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// ggml's `kvalues_iq4nl`: the 16 non-linear code values.
pub const KVALUES_IQ4NL: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Decodes one IQ4_NL block of 32 values: value `j` in the low nibble of byte `j`, value `j + 16` in
/// the high nibble.
#[inline]
pub fn dequantize_iq4_nl_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= IQ4_NL_BLOCK_BYTES);
    debug_assert!(out.len() >= IQ4_NL_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    for j in 0..16 {
        let b = block[2 + j];
        out[j] = d * KVALUES_IQ4NL[(b & 0x0f) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
    }
}

// ---- K-quants: 256 elements per super-block ----

pub const K_QUANT_BLOCK_ELEMS: usize = 256;

/// Q6_K: 210 bytes, `ql[128]`, `qh[64]`, `scales[16]`, `fp16 d` last.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Decodes one Q6_K super-block (256 values).
#[inline]
pub fn dequantize_q6_k_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q6_K_BLOCK_BYTES);
    debug_assert!(out.len() >= K_QUANT_BLOCK_ELEMS);
    let d = f16_at(block, 208);
    let sc = &block[192..208];
    for half in 0..2 {
        let ql = &block[half * 64..];
        let qh = &block[128 + half * 32..];
        let s = &sc[half * 8..];
        let y = &mut out[half * 128..(half + 1) * 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0f) as i32 | (((qh[l] >> 0) & 3) as i32) << 4) - 32;
            let q2 = ((ql[l + 32] & 0x0f) as i32 | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
            let q3 = ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
            let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
            y[l] = d * (s[is] as i8) as f32 * q1 as f32;
            y[l + 32] = d * (s[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (s[is + 4] as i8) as f32 * q3 as f32;
            y[l + 96] = d * (s[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// Q4_K: 144 bytes, `fp16 d`, `fp16 dmin`, `scales[12]`, `qs[128]`.
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// ggml's 6-bit scale/min unpacking for the k-quants.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Decodes one Q4_K super-block (256 values).
#[inline]
pub fn dequantize_q4_k_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q4_K_BLOCK_BYTES);
    debug_assert!(out.len() >= K_QUANT_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let mn = f16_at(block, 2);
    let scales = &block[4..16];
    let mut q = &block[16..144];
    let mut is = 0usize;
    for chunk in out.chunks_exact_mut(64) {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * sc1 as f32;
        let mm1 = mn * m1 as f32;
        let d2 = d * sc2 as f32;
        let mm2 = mn * m2 as f32;
        for l in 0..32 {
            chunk[l] = d1 * (q[l] & 0x0f) as f32 - mm1;
            chunk[l + 32] = d2 * (q[l] >> 4) as f32 - mm2;
        }
        q = &q[32..];
        is += 2;
    }
}

/// Q5_K: 176 bytes, `fp16 d`, `fp16 dmin`, `scales[12]`, `qh[32]`, `qs[128]`.
pub const Q5_K_BLOCK_BYTES: usize = 176;

/// Decodes one Q5_K super-block (256 values).
#[inline]
pub fn dequantize_q5_k_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q5_K_BLOCK_BYTES);
    debug_assert!(out.len() >= K_QUANT_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let mn = f16_at(block, 2);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let mut ql = &block[48..176];
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for chunk in out.chunks_exact_mut(64) {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * sc1 as f32;
        let mm1 = mn * m1 as f32;
        let d2 = d * sc2 as f32;
        let mm2 = mn * m2 as f32;
        for l in 0..32 {
            let v0 = (ql[l] & 0x0f) + if qh[l] & u1 != 0 { 16 } else { 0 };
            let v1 = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            chunk[l] = d1 * v0 as f32 - mm1;
            chunk[l + 32] = d2 * v1 as f32 - mm2;
        }
        ql = &ql[32..];
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
}

/// Q3_K: 110 bytes, `hmask[32]`, `qs[64]`, `scales[12]`, `fp16 d` last.
pub const Q3_K_BLOCK_BYTES: usize = 110;

/// Decodes one Q3_K super-block (256 values).
#[inline]
pub fn dequantize_q3_k_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q3_K_BLOCK_BYTES);
    debug_assert!(out.len() >= K_QUANT_BLOCK_ELEMS);
    let hm = &block[0..32];
    let mut q = &block[32..96];
    let d_all = f16_at(block, 108);

    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes([
            block[96 + i * 4],
            block[96 + i * 4 + 1],
            block[96 + i * 4 + 2],
            block[96 + i * 4 + 3],
        ]);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut scales = [0i8; 16];
    for i in 0..4 {
        for j in 0..4 {
            scales[i * 4 + j] = ((aux[i] >> (j * 8)) & 0xff) as u8 as i8;
        }
    }

    let mut is = 0usize;
    let mut m: u8 = 1;
    for half in 0..2 {
        let y = &mut out[half * 128..(half + 1) * 128];
        let mut shift = 0u32;
        for j in 0..4 {
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let code = ((q[l] as u32 >> shift) & 3) as i32;
                let sub = if hm[l] & m != 0 { 0 } else { 4 };
                y[j * 32 + l] = dl * (code - sub) as f32;
            }
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let code = ((q[l + 16] as u32 >> shift) & 3) as i32;
                let sub = if hm[l + 16] & m != 0 { 0 } else { 4 };
                y[j * 32 + 16 + l] = dl * (code - sub) as f32;
            }
            shift += 2;
            m = m.wrapping_shl(1);
        }
        q = &q[32..];
    }
}

/// IQ4_XS: 136 bytes, `fp16 d`, `uint16 scales_h`, `scales_l[4]`, `qs[128]`.
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Decodes one IQ4_XS super-block (256 values): eight 32-element groups sharing IQ4_NL's codebook.
#[inline]
pub fn dequantize_iq4_xs_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= IQ4_XS_BLOCK_BYTES);
    debug_assert!(out.len() >= K_QUANT_BLOCK_ELEMS);
    let d = f16_at(block, 0);
    let scales_h = read_u16(block, 2);
    let scales_l = &block[4..8];
    let mut qs = &block[8..];
    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        let y = &mut out[ib * 32..(ib + 1) * 32];
        for j in 0..16 {
            y[j] = dl * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32;
            y[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
        qs = &qs[16..];
    }
}

// ---- whole-buffer helpers ----

macro_rules! dequantize_all {
    ($name:ident, $block:ident, $body:ident, $elems:ident, $bytes:ident, $fmt:expr) => {
        /// Decodes `n` values (a multiple of the block's element count) into `out`.
        pub fn $name(blocks: &[u8], n: usize, out: &mut [f32]) {
            assert_eq!(
                n % $elems,
                0,
                "{} needs a multiple of {} values",
                $fmt,
                $elems
            );
            assert!(blocks.len() >= n / $elems * $bytes);
            assert!(out.len() >= n);
            for b in 0..n / $elems {
                let start = b * $bytes;
                let mut tmp = [0f32; $elems];
                $body(&blocks[start..start + $bytes], &mut tmp);
                out[b * $elems..(b + 1) * $elems].copy_from_slice(&tmp);
            }
        }
    };
}

dequantize_all!(dequantize_q2_0, Q2_0, dequantize_q2_0_block, Q2_0_BLOCK_ELEMS, Q2_0_BLOCK_BYTES, "Q2_0");
dequantize_all!(dequantize_q8_0, Q8_0, dequantize_q8_0_block, Q8_0_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, "Q8_0");
dequantize_all!(dequantize_q4_0, Q4_0, dequantize_q4_0_block, Q4_0_BLOCK_ELEMS, Q4_0_BLOCK_BYTES, "Q4_0");
dequantize_all!(dequantize_q5_0, Q5_0, dequantize_q5_0_block, Q5_0_BLOCK_ELEMS, Q5_0_BLOCK_BYTES, "Q5_0");
dequantize_all!(dequantize_q5_1, Q5_1, dequantize_q5_1_block, Q5_1_BLOCK_ELEMS, Q5_1_BLOCK_BYTES, "Q5_1");
dequantize_all!(dequantize_iq4_nl, IQ4_NL, dequantize_iq4_nl_block, IQ4_NL_BLOCK_ELEMS, IQ4_NL_BLOCK_BYTES, "IQ4_NL");
dequantize_all!(dequantize_q6_k, Q6_K, dequantize_q6_k_block, K_QUANT_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, "Q6_K");
dequantize_all!(dequantize_q4_k, Q4_K, dequantize_q4_k_block, K_QUANT_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, "Q4_K");
dequantize_all!(dequantize_q5_k, Q5_K, dequantize_q5_k_block, K_QUANT_BLOCK_ELEMS, Q5_K_BLOCK_BYTES, "Q5_K");
dequantize_all!(dequantize_q3_k, Q3_K, dequantize_q3_k_block, K_QUANT_BLOCK_ELEMS, Q3_K_BLOCK_BYTES, "Q3_K");
dequantize_all!(dequantize_iq4_xs, IQ4_XS, dequantize_iq4_xs_block, K_QUANT_BLOCK_ELEMS, IQ4_XS_BLOCK_BYTES, "IQ4_XS");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32_to_f16;

    fn scale(v: f32) -> [u8; 2] {
        f32_to_f16(v).to_le_bytes()
    }

    #[test]
    fn q8_0_block_scales_and_signs() {
        let mut block = [0u8; Q8_0_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(0.5));
        block[2] = 2; // -> 1.0
        block[3] = 0xfe; // -2 as i8 -> -1.0
        let mut out = [0f32; Q8_0_BLOCK_ELEMS];
        dequantize_q8_0_block(&block, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn iq4_nl_uses_the_non_linear_codebook() {
        let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(1.0));
        block[2] = 0x80; // low nibble 0 -> -127, high nibble 8 -> 1
        let mut out = [0f32; IQ4_NL_BLOCK_ELEMS];
        dequantize_iq4_nl_block(&block, &mut out);
        assert_eq!(out[0], -127.0);
        assert_eq!(out[16], 1.0);
    }

    #[test]
    fn q2_0_block_maps_four_codes_lsb_first() {
        let mut block = [0u8; Q2_0_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(2.0));
        // byte 0: codes 0,1,2,3 -> -1,0,+1,+2 times d
        block[2] = 0b11_10_01_00;
        let mut out = [0f32; Q2_0_BLOCK_ELEMS];
        dequantize_q2_0_block(&block, &mut out);
        assert_eq!(&out[0..4], &[-2.0, 0.0, 2.0, 4.0]);
        assert_eq!(out[4], -2.0);
    }

    #[test]
    fn q4_0_block_splits_nibbles_at_sixteen() {
        let mut block = [0u8; Q4_0_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(0.5));
        block[2] = 0x90; // low 0 -> -8*0.5 = -4, high 9 -> 1*0.5 = 0.5
        let mut out = [0f32; Q4_0_BLOCK_ELEMS];
        dequantize_q4_0_block(&block, &mut out);
        assert_eq!(out[0], -4.0);
        assert_eq!(out[16], 0.5);
    }

    #[test]
    fn q5_0_uses_qh_bits_for_the_fifth_bit() {
        let mut block = [0u8; Q5_0_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(1.0));
        // qh bit 0 set -> element 0 has its fifth bit; byte 0 low nibble 1 -> element 0.
        block[2] = 0x01;
        block[6] = 0x01; // byte 0: low 1 (element 0), high 0 (element 16)
        let mut out = [0f32; Q5_0_BLOCK_ELEMS];
        dequantize_q5_0_block(&block, &mut out);
        // element 0: low 1 + qh bit0 (16) = 17 -> 17-16 = 1.0
        assert_eq!(out[0], 1.0);
        // element 1: low 0 + qh bit1 (0) = 0 -> -16.0
        assert_eq!(out[1], -16.0);
    }

    #[test]
    fn q5_1_is_asymmetric() {
        let mut block = [0u8; Q5_1_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(2.0));
        block[2..4].copy_from_slice(&scale(-1.0));
        block[8] = 0x31; // element 0 code 1, element 16 code 3
        let mut out = [0f32; Q5_1_BLOCK_ELEMS];
        dequantize_q5_1_block(&block, &mut out);
        assert_eq!(out[0], 2.0 * 1.0 - 1.0);
        assert_eq!(out[16], 2.0 * 3.0 - 1.0);
    }

    #[test]
    fn q4_k_min_is_subtracted_per_half() {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(1.0));
        block[2..4].copy_from_slice(&scale(1.0));
        // scales bytes 0..3 -> first d=1, m=1; scales 1 -> d=1,m=1 etc? For j=0: sc=q[0]&63, m=q[4]&63.
        // bytes 4..8 are the mins. Set sc0=1 (d1), sc1=1 (d2), m0=2, m1=1.
        block[4] = 1;
        block[5] = 1;
        block[8] = 2;
        block[9] = 1;
        block[16] = 0x35; // low 5 -> 1*5-2 = 3; high 3 -> 1*3-1 = 2
        let mut out = [0f32; K_QUANT_BLOCK_ELEMS];
        dequantize_q4_k_block(&block, &mut out);
        assert_eq!(out[0], 3.0);
        assert_eq!(out[32], 2.0);
    }

    #[test]
    fn q6_k_reads_the_four_scales_in_order() {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        block[208..210].copy_from_slice(&scale(1.0));
        block[192] = 1; // sc[0] = 1 -> q1 for l=0
        block[194] = 2; // sc[2]
        block[196] = 3; // sc[4]
        block[198] = 4; // sc[6]
        block[0] = 1; // low nibble 1 -> q1 = 1 - 32 = -31; high nibble 0 -> q3 = -32
        block[32] = 1; // q2
        block[128] = 0;
        let mut out = [0f32; K_QUANT_BLOCK_ELEMS];
        dequantize_q6_k_block(&block, &mut out);
        assert_eq!(out[0], -31.0);
        assert_eq!(out[32], 2.0 * -31.0);
        assert_eq!(out[64], -96.0); // high nibble 0 -> -32 * 3 = -96
    }

    #[test]
    fn iq4_xs_groups_share_the_codebook() {
        let mut block = [0u8; IQ4_XS_BLOCK_BYTES];
        block[0..2].copy_from_slice(&scale(1.0));
        // group 0 scale = 32 -> 0; group 1 low nibble 33? scales_l byte0 high nibble = 1 -> ls=1-32=-31
        block[4] = 0x10; // group 0 scale nibble 0, group 1 nibble 1
        block[8] = 0x08; // group 0 qs[0] low nibble 8 -> codebook 1
        block[24] = 0x08; // group 1's first qs byte is at 8 + 16
        let mut out = [0f32; K_QUANT_BLOCK_ELEMS];
        dequantize_iq4_xs_block(&block, &mut out);
        assert_eq!(out[0], -32.0);
        assert_eq!(out[32], -31.0);
    }
}
