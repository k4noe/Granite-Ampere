//! FP8 formats: E4M3 codes, E8M0 power-of-two scales, and the MXFP4 / MXFP8 block layouts built on
//! them.

use crate::fp4::kvalue_fp4;

/// An E4M3 code (1 sign, 4 exponent, 3 mantissa, bias 7) as `f32`.
///
/// The format's largest magnitude is 448, which is why the pack's tensor scales divide by it. The
/// `e = 15, m = 7` patterns are E4M3's NaN; `dequant.hpp`'s table maps them to `0.0`, and so does
/// this reference to match the C++ dequantiser byte for byte.
#[inline]
pub fn decode_e4m3(code: u8) -> f32 {
    let sign = (code >> 7) & 1;
    let exp = (code >> 3) & 0xf;
    let mant = code & 0x7;

    if exp == 0 && mant == 0 {
        return if sign == 1 { -0.0 } else { 0.0 };
    }
    if exp == 0xf && mant == 0x7 {
        return 0.0;
    }

    // Subnormals: mantissa / 8 * 2^-6.
    let magnitude = if exp == 0 {
        (mant as f32 / 8.0) * 2f32.powi(-6)
    } else {
        (1.0 + mant as f32 / 8.0) * 2f32.powi(exp as i32 - 7)
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// An E8M0 byte as `f32`: a pure power of two, `2^(byte - 127)`.
///
/// 255 maps to `0.0`, matching `ue8m0_to_fp32` in `dequant.hpp` (rather than NaN). Every other byte
/// is a finite power of two, including the subnormal range `2^-127`.
#[inline]
pub fn decode_e8m0(byte: u8) -> f32 {
    if byte == 0xff {
        0.0
    } else if byte == 0 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else {
        f32::from_bits((byte as u32) << 23)
    }
}

/// The MXFP4 / MXFP8 block scales are E8M0 bytes; this names the conversion for those call sites.
#[inline]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    decode_e8m0(byte)
}

/// ggml's MXFP4 scale: `2^(byte - 128)`, used with the doubled [`kvalue_fp4`] codes.
///
/// Matches `e8m0_to_fp32_half` in `dequant.hpp` exactly, including `byte == 255` (2^127) and the
/// subnormal first two encodings.
#[inline]
pub fn e8m0_to_f32_half(byte: u8) -> f32 {
    let bits: u32 = if byte < 2 {
        0x0020_0000u32 << byte
    } else {
        ((byte as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

/// The values per MXFP4 block: one E8M0 scale and 16 packed E2M1 bytes.
pub const MXFP4_BLOCK_ELEMS: usize = 32;
/// The bytes per MXFP4 block: 1 scale + 16 packed bytes.
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// Decodes one MXFP4 block: 32 values in 17 bytes.
///
/// Layout: the E8M0 scale byte, then 16 bytes where byte `i` holds element `i` in its low nibble
/// and element `i + 16` in its high nibble — the same split-half convention as Q4_0, NOT pairs of
/// adjacent elements. The code table is ggml's doubled `kvalues_fp4` against the halved scale.
/// `out` must hold 32 values.
#[inline]
pub fn decode_mxfp4_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(out.len(), MXFP4_BLOCK_ELEMS);
    let scale = e8m0_to_f32_half(block[0]);
    for i in 0..16 {
        let b = block[1 + i];
        out[i] = kvalue_fp4(b & 0x0f) * scale;
        out[i + 16] = kvalue_fp4(b >> 4) * scale;
    }
}

/// The values per MXFP8 block: four 32-value sub-blocks.
pub const MXFP8_BLOCK_ELEMS: usize = 128;
/// The bytes per MXFP8 block: 4 UE8M0 scales + 128 E4M3 codes.
pub const MXFP8_BLOCK_BYTES: usize = 132;

/// Decodes one MXFP8 block: 128 values in 132 bytes.
///
/// Layout: four UE8M0 scale bytes (one per 32-value sub-block), then 128 E4M3 codes in order, so
/// code `k` belongs to sub-block `k / 32`. `out` must hold 128 values.
#[inline]
pub fn decode_mxfp8_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP8_BLOCK_BYTES);
    debug_assert_eq!(out.len(), MXFP8_BLOCK_ELEMS);
    let scales: [f32; 4] = [
        decode_e8m0(block[0]),
        decode_e8m0(block[1]),
        decode_e8m0(block[2]),
        decode_e8m0(block[3]),
    ];
    for k in 0..MXFP8_BLOCK_ELEMS {
        out[k] = decode_e4m3(block[4 + k]) * scales[k / 32];
    }
}

/// Decodes a whole matrix stored as MXFP4 blocks, row-major with `k / 32` blocks per row.
pub fn decode_mxfp4_matrix(blocks: &[u8], rows: usize, k: usize, out: &mut [f32]) {
    assert_eq!(k % MXFP4_BLOCK_ELEMS, 0, "MXFP4 needs k a multiple of 32");
    assert!(out.len() >= rows * k);
    let per_row = k / MXFP4_BLOCK_ELEMS;
    for r in 0..rows {
        for b in 0..per_row {
            let at = (r * per_row + b) * MXFP4_BLOCK_BYTES;
            let o = r * k + b * MXFP4_BLOCK_ELEMS;
            decode_mxfp4_block(
                &blocks[at..at + MXFP4_BLOCK_BYTES],
                &mut out[o..o + MXFP4_BLOCK_ELEMS],
            );
        }
    }
}

/// Decodes a whole matrix stored as MXFP8 blocks, row-major with `k / 128` blocks per row.
pub fn decode_mxfp8_matrix(blocks: &[u8], rows: usize, k: usize, out: &mut [f32]) {
    assert_eq!(k % MXFP8_BLOCK_ELEMS, 0, "MXFP8 needs k a multiple of 128");
    assert!(out.len() >= rows * k);
    let per_row = k / MXFP8_BLOCK_ELEMS;
    for r in 0..rows {
        for b in 0..per_row {
            let at = (r * per_row + b) * MXFP8_BLOCK_BYTES;
            let o = r * k + b * MXFP8_BLOCK_ELEMS;
            decode_mxfp8_block(
                &blocks[at..at + MXFP8_BLOCK_BYTES],
                &mut out[o..o + MXFP8_BLOCK_ELEMS],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_covers_its_landmarks() {
        assert_eq!(decode_e4m3(0x00), 0.0);
        assert_eq!(decode_e4m3(0x80), -0.0);
        // exp 7 is 2^0, so 0x38 = 1.0 and 0x3c = 1.5.
        assert_eq!(decode_e4m3(0x38), 1.0);
        assert_eq!(decode_e4m3(0x3c), 1.5);
        assert_eq!(decode_e4m3(0xb8), -1.0);
        // The format's maximum: exp 15, mantissa 6 -> 1.75 * 256 = 448.
        assert_eq!(decode_e4m3(0x7e), 448.0);
        assert_eq!(decode_e4m3(0xfe), -448.0);
        // The E4M3 NaN patterns decode to zero, as dequant.hpp's table does.
        assert_eq!(decode_e4m3(0x7f), 0.0);
        assert_eq!(decode_e4m3(0xff), 0.0);
        // Smallest subnormal: (1/8) * 2^-6.
        assert_eq!(decode_e4m3(0x01), 2f32.powi(-9));
    }

    #[test]
    fn e4m3_matches_the_packs_scale_divisor() {
        // The converter divides an amax by 448 to get the tensor scale, so 448 must decode exactly.
        assert_eq!(decode_e4m3(0x7e) / 448.0, 1.0);
    }

    #[test]
    fn e8m0_is_a_power_of_two() {
        assert_eq!(decode_e8m0(127), 1.0);
        assert_eq!(decode_e8m0(128), 2.0);
        assert_eq!(decode_e8m0(126), 0.5);
        assert_eq!(decode_e8m0(0), f32::from_bits(0x0040_0000));
        assert_eq!(decode_e8m0(255), 0.0);
        assert_eq!(e8m0_to_f32_half(0), f32::from_bits(0x0020_0000));
        assert_eq!(e8m0_to_f32_half(1), f32::from_bits(0x0040_0000));
        assert_eq!(e8m0_to_f32_half(127), 0.5);
        assert_eq!(e8m0_to_f32_half(128), 1.0);
    }

    #[test]
    fn mxfp4_block_splits_nibbles_at_sixteen() {
        // scale byte 128 -> half of E8M0 2^1 = 1.0; doubled codes: code 1 is 1.0, code 2 is 2.0,
        // code 7 is 12.0. Byte 0 holds element 0 low and element 16 high.
        let mut block = [0u8; MXFP4_BLOCK_BYTES];
        block[0] = 128;
        block[1] = 0x01; // low code 1 -> 1.0, high code 0 -> 0.0
        block[2] = 0x72; // low code 2 -> 2.0, high code 7 -> 12.0
        let mut out = [0f32; MXFP4_BLOCK_ELEMS];
        decode_mxfp4_block(&block, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 2.0);
        assert_eq!(out[16], 0.0);
        assert_eq!(out[17], 12.0);
        // The interleaved (pair) reading would put the high nibble at index 1; assert it did not.
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn mxfp4_block_scales_by_a_power_of_two() {
        let mut block = [0u8; MXFP4_BLOCK_BYTES];
        block[0] = 129; // half scale 2^(129-128) = 2.0
        block[1] = 0x11; // doubled code 1 = 1.0, times 2.0 = 2.0
        block[2] = 0x11;
        let mut out = [0f32; MXFP4_BLOCK_ELEMS];
        decode_mxfp4_block(&block, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[16], 2.0);
    }

    #[test]
    fn mxfp8_block_uses_four_sub_block_scales() {
        let mut block = [0u8; MXFP8_BLOCK_BYTES];
        block[0] = 127; // sub-block 0: x1
        block[1] = 128; // sub-block 1: x2
        block[2] = 126; // sub-block 2: x0.5
        block[3] = 127; // sub-block 3: x1
        block[4] = 0x38; // 1.0 in sub-block 0
        block[4 + 32] = 0x38; // 1.0 in sub-block 1
        block[4 + 64] = 0x38; // 1.0 in sub-block 2
        block[4 + 96] = 0x38; // 1.0 in sub-block 3
        let mut out = [0f32; MXFP8_BLOCK_ELEMS];
        decode_mxfp8_block(&block, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[32], 2.0);
        assert_eq!(out[64], 0.5);
        assert_eq!(out[96], 1.0);
    }
}
