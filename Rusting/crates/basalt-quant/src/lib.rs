//! The block formats a `.basalt` pack stores weights in.
//!
//! Every function here is a **reference**: it defines the exact arithmetic the CUDA kernels must
//! reproduce, so a disagreement between the two engines can be localised to a format rather than to
//! a kernel. The rules are the ones `docs/precision/*.md` describes and `tools/convert/*.py` writes.
//!
//! Two families:
//!
//! * **Block-scaled 4/8-bit floats** — NVFP4, MXFP4, MXFP8, F8_E4M3. A block of values shares a
//!   power-of-two or UE4M3 scale, and each value is a 4- or 8-bit float code.
//! * **ggml affine quants** — Q8_0 and the k-quants, where a block stores an f16 scale, a minimum,
//!   and packed low-bit codes.

pub mod fp4;
pub mod fp8;
pub mod ggml;

pub use fp4::{
    NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, NVFP4_GROUP_BYTES, NVFP4_GROUP_ELEMS, Nvfp4Planes,
    Nvfp4Tail, decode_e2m1, decode_nvfp4_blob, decode_nvfp4_block, decode_nvfp4_group, e2m1_code,
    expert_data_bytes, expert_stride_bytes, kvalue_fp4, tail_offset, ue4m3_to_f32,
    ue4m3_to_f32_half,
};
pub use fp8::{
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, MXFP8_BLOCK_BYTES, MXFP8_BLOCK_ELEMS, decode_e4m3,
    decode_e8m0, decode_mxfp4_block, decode_mxfp4_matrix, decode_mxfp8_block, decode_mxfp8_matrix,
    e8m0_to_f32_half, ue8m0_to_f32,
};
pub use ggml::{
    IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, K_QUANT_BLOCK_ELEMS,
    Q2_0_BLOCK_BYTES, Q2_0_BLOCK_ELEMS, Q3_K_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS,
    Q4_K_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q5_0_BLOCK_ELEMS, Q5_1_BLOCK_BYTES, Q5_1_BLOCK_ELEMS,
    Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, dequantize_iq4_nl,
    dequantize_iq4_nl_block, dequantize_iq4_xs, dequantize_iq4_xs_block, dequantize_q2_0,
    dequantize_q2_0_block, dequantize_q3_k, dequantize_q3_k_block, dequantize_q4_0,
    dequantize_q4_0_block, dequantize_q4_k, dequantize_q4_k_block, dequantize_q5_0,
    dequantize_q5_0_block, dequantize_q5_1, dequantize_q5_1_block, dequantize_q5_k,
    dequantize_q5_k_block, dequantize_q6_k, dequantize_q6_k_block, dequantize_q8_0,
    dequantize_q8_0_block,
};

/// A half-precision float, decoded to `f32`.
///
/// Used by the k-quants' block scales, which are stored as IEEE 754 binary16.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                // Subnormal: value = frac * 2^-24. Normalise by shifting left until bit 10 is set,
                // which takes `s` places, then the exponent is 113 - s.
                let s = frac.leading_zeros() - 21;
                let exp32 = 113 - s;
                (sign << 31) | (exp32 << 23) | (((frac << s) & 0x3ff) << 13)
            }
        }
        0x1f => (sign << 31) | 0x7f80_0000 | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

/// A bfloat16, decoded to `f32` by shifting the high 16 bits into place — the exact widening the
/// dense index's `Bf16InF32` kind performs.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// `f32` to IEEE 754 binary16, round to nearest even.
///
/// The reader never needs this — packs store halves, not produce them — but the tests build blocks
/// with known scales, and a hand-written encoder there would be one more thing to get wrong.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        // Infinity or NaN: keep the sign, and a NaN keeps a non-zero mantissa.
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow to infinity
    }
    if unbiased < -24 {
        return sign; // underflow to zero
    }
    if unbiased < -14 {
        // Subnormal: shift the implicit 1 in and round.
        let shift = (-14 - unbiased) as u32;
        let mant = (frac | 0x0080_0000) >> (13 + shift);
        let rem = (frac | 0x0080_0000) & ((1 << (13 + shift)) - 1);
        let half = 1u32 << (12 + shift);
        let round = (rem > half || (rem == half && (mant & 1) == 1)) as u32;
        return sign | (mant as u16 + round as u16);
    }
    let mant = frac >> 13;
    let rem = frac & 0x1fff;
    let mut out = ((unbiased + 15) as u16) << 10 | mant as u16;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1) {
        out += 1; // the carry propagates into the exponent correctly
    }
    sign | out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        // 0.5, and a subnormal (2^-24).
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
    }

    #[test]
    fn bf16_is_the_high_half() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }
}
