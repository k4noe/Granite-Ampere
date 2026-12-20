//! FP4 formats: the E2M1 code, the UE4M3 group scale, and the two NVFP4 layouts a pack stores.
//!
//! Two distinct NVFP4 layouts exist and they are **not** interchangeable — reading one as the other
//! gives plausible but wrong weights:
//!
//! * [`decode_nvfp4_block`] — ggml's 36-byte block of 64 values: four UE4M3 sub-block scales, then 32
//!   code bytes where byte `8s + j` holds value `16s + j` in its low nibble and `16s + j + 8` in its
//!   high nibble. This is what the `experts` blobs and the dense pool use.
//! * [`Nvfp4Planes`] — the pack's tensor type 45, a row-major matrix of codes with tiled scales.
//!   Byte `b` of a row holds E2M1 value `2b` low and `2b + 1` high: interleaved, unlike the block form.
//!
//! The scale conventions also differ. ggml stores E2M1 codes **doubled** (`kvalues_fp4`) against a
//! **halved** scale; the planes layout stores real E2M1 values against the whole scale. Both are
//! reproduced here as they are written, because the pack's bytes are validated against those exact
//! rules and "mathematically equal" is not the same as "byte for byte equal".

/// The E2M1 magnitudes, indexed by the code's low three bits.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// ggml's `kvalues_fp4`: the E2M1 magnitudes doubled, with bit 3 as the sign. Kept as a table because
/// the reference dequantiser uses it verbatim, and the pack's bytes are validated against that.
const KVALUES_FP4: [f32; 16] =
    [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0];

/// One E2M1 code (bit 3 is the sign, bits 2..0 the magnitude index) as `f32`.
#[inline]
pub fn decode_e2m1(code: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[(code & 0x7) as usize];
    if code & 0x8 != 0 { -mag } else { mag }
}

/// ggml's doubled-code spelling of [`decode_e2m1`], for the block layouts that store it that way.
#[inline]
pub fn kvalue_fp4(code: u8) -> f32 {
    KVALUES_FP4[(code & 0xf) as usize]
}

/// The nearest E2M1 code for `v`, ties to even, saturated at ±6.
///
/// The thresholds are the midpoints between adjacent magnitudes, which is what the CUDA quantiser
/// (`kv4_e2m1_code`) uses; a tie goes to the even magnitude index, matching the hardware's round-to-
/// nearest-even.
#[inline]
pub fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let m: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    m | ((v.is_sign_negative() as u8) << 3)
}

/// A UE4M3 byte (E4M3 with the sign bit ignored) as `f32`, **halved**.
///
/// This is ggml's convention: the sub-block scale decodes to half its E4M3 value because the codes
/// are stored doubled. `0x00` and `0x7F` both decode to zero — `0x7F` is E4M3's NaN, and ggml maps it
/// to zero rather than propagating it.
#[inline]
pub fn ue4m3_to_f32_half(x: u8) -> f32 {
    let x = x & 0x7f;
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let e = (x >> 3) & 0xf;
    let m = x & 0x7;
    let raw = if e == 0 {
        // Subnormal: m * 2^-9.
        (m as f32) * 2f32.powi(-9)
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    };
    raw * 0.5
}

/// A UE4M3 byte as `f32`, **whole**: bit 7 ignored, `0x7F` as zero.
///
/// This is the convention the CUDA kernels use (`ue4m3_f16x2`) and the one [`Nvfp4Planes`] stores.
#[inline]
pub fn ue4m3_to_f32(x: u8) -> f32 {
    let x = x & 0x7f;
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let e = (x >> 3) & 0xf;
    let m = x & 0x7;
    if e == 0 {
        (m as f32) * 2f32.powi(-9)
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    }
}

/// The values per NVFP4 block (ggml's spelling): four sub-blocks of 16.
pub const NVFP4_BLOCK_ELEMS: usize = 64;
/// The bytes per NVFP4 block: 4 UE4M3 scales + 32 packed code bytes.
pub const NVFP4_BLOCK_BYTES: usize = 36;
/// The values each NVFP4 sub-block scale covers.
pub const NVFP4_SUBBLOCK_ELEMS: usize = 16;

/// Decodes one ggml NVFP4 block: 64 values in 36 bytes.
///
/// `out` must hold 64 values. The tensor's own FP32 scale is applied by the caller.
#[inline]
pub fn decode_nvfp4_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= NVFP4_BLOCK_BYTES);
    debug_assert!(out.len() >= NVFP4_BLOCK_ELEMS);
    for s in 0..4 {
        let sc = ue4m3_to_f32_half(block[s]);
        for j in 0..8 {
            let b = block[4 + 8 * s + j];
            out[16 * s + j] = kvalue_fp4(b & 0x0f) * sc;
            out[16 * s + j + 8] = kvalue_fp4(b >> 4) * sc;
        }
    }
}

/// The FP32 tail an NVFP4 expert blob ends in: the gate, up and down tensor scales.
///
/// The fourth word is padding. `blob_bytes` rounds the tail up to a whole number of 36-byte blocks,
/// which is what makes MMQ able to stride experts in whole blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4Tail {
    pub s_gate: f32,
    pub s_up: f32,
    pub s_down: f32,
}

impl Nvfp4Tail {
    /// Reads the tail from the last 16 bytes of an expert blob.
    pub fn read(blob: &[u8]) -> Self {
        let at = blob.len() - 16;
        let f = |o: usize| f32::from_le_bytes(blob[at + o..at + o + 4].try_into().unwrap());
        Self { s_gate: f(0), s_up: f(4), s_down: f(8) }
    }
}

/// Where an expert's FP32 tail begins, for a gate/up/down triple of these widths.
///
/// Mirrors `basalt::kernels::moe::tail_offset` exactly: gate and up are `[ff][hidden]` and down is
/// `[hidden][ff]`, each stored as whole 36-byte blocks of 64 values, and the tail follows. Note the
/// block count is computed per matrix (`hidden / 64`, `ff / 64`) rather than over the product, so a
/// width that is not a multiple of 64 does not silently absorb the remainder.
pub fn tail_offset(hidden: usize, ff: usize) -> usize {
    let gu = 2 * ff * (hidden / 64) * NVFP4_BLOCK_BYTES;
    let down = hidden * (ff / 64) * NVFP4_BLOCK_BYTES;
    gu + down
}

/// An expert blob's **data** bytes: its three matrices plus the 16-byte tail.
///
/// This is the number a pack's `experts.layout` states, and the distance between consecutive experts
/// in the `experts` section.
pub fn expert_data_bytes(hidden: usize, ff: usize) -> usize {
    tail_offset(hidden, ff) + 16
}

/// An expert's **stride** in the MMQ path: the data rounded up to a multiple of 144.
///
/// 144 is four 36-byte blocks, so striding experts in whole blocks stays 16-byte aligned. This is
/// larger than [`expert_data_bytes`] whenever the tail does not already land on a block boundary,
/// and the two are **not** interchangeable: a reader that uses this as the gap between experts in
/// the file reads every expert after the first at the wrong offset.
pub fn expert_stride_bytes(hidden: usize, ff: usize) -> usize {
    expert_data_bytes(hidden, ff).div_ceil(144) * 144
}

/// Decodes a whole NVFP4 expert blob into gate, up and down matrices.
///
/// `gate_up` receives `2 * ff * hidden` values (gate rows then up rows) and `down` receives
/// `hidden * ff` values. Both are the real E2M1 values times the whole UE4M3 scale times the tail's
/// own scale for that matrix.
pub fn decode_nvfp4_blob(
    blob: &[u8],
    hidden: usize,
    ff: usize,
    gate_up: &mut [f32],
    down: &mut [f32],
) {
    let tail = Nvfp4Tail::read(blob);
    // Gate and up are each `[ff][hidden]`; `gu_blocks` is the total for both matrices. The old
    // count omitted the factor 2, so only half of gate/up was filled and `down` read the middle of
    // gate's data.
    let gate_blocks = ff * (hidden / NVFP4_BLOCK_ELEMS);
    let gu_blocks = 2 * gate_blocks;
    let d_blocks = hidden * (ff / NVFP4_BLOCK_ELEMS);

    let mut scratch = [0f32; NVFP4_BLOCK_ELEMS];
    for b in 0..gu_blocks {
        decode_nvfp4_block(&blob[b * NVFP4_BLOCK_BYTES..], &mut scratch);
        // The block form stores doubled codes against a halved scale, so multiply back by the tail.
        let scale = if b < gate_blocks { tail.s_gate } else { tail.s_up };
        for (k, v) in scratch.iter().enumerate() {
            gate_up[b * NVFP4_BLOCK_ELEMS + k] = v * scale;
        }
    }
    let down_at = gu_blocks * NVFP4_BLOCK_BYTES;
    for b in 0..d_blocks {
        decode_nvfp4_block(&blob[down_at + b * NVFP4_BLOCK_BYTES..], &mut scratch);
        for (k, v) in scratch.iter().enumerate() {
            down[b * NVFP4_BLOCK_ELEMS + k] = v * tail.s_down;
        }
    }
}

/// One 16-value group of an NVFP4 group-quantised matrix: one UE4M3 scale and eight code bytes.
pub const NVFP4_GROUP_ELEMS: usize = 16;
/// The bytes per 16-value group: 1 scale + 8 packed codes.
pub const NVFP4_GROUP_BYTES: usize = 9;

/// Decodes one 16-value group: value `j` in the low nibble of byte `j`, value `j + 8` in the high one.
#[inline]
pub fn decode_nvfp4_group(group: &[u8], out: &mut [f32]) {
    debug_assert!(group.len() >= NVFP4_GROUP_BYTES);
    debug_assert!(out.len() >= NVFP4_GROUP_ELEMS);
    let sc = ue4m3_to_f32(group[0]);
    for j in 0..8 {
        let b = group[1 + j];
        out[j] = decode_e2m1(b & 0x0f) * sc;
        out[j + 8] = decode_e2m1(b >> 4) * sc;
    }
}

/// The tiled-scale NVFP4 layout (the pack's tensor type 45).
///
/// For a matrix of `rows` x `k` (rows a multiple of 128, k a multiple of 64) one buffer holds:
///
/// * codes — `rows * k / 2` bytes at offset 0. Byte `b` of a row holds E2M1 value `2b` in its low
///   nibble and `2b + 1` in its high nibble: **interleaved**, unlike the block form.
/// * scales — `rows * k / 16` UE4M3 bytes at offset `rows * k / 2`, one per 16 values, in 512-byte
///   tiles of 128 rows x 4 groups. Within a tile the byte for `(row, group)` sits at
///   `(row % 32) * 16 + ((row % 128) / 32) * 4 + group % 4`, tiles ordered row-block major.
///
/// The buffer is exactly as long as ggml's NVFP4 blocks (36 bytes per 64 values), so a matrix
/// converts in place through a copy.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4Planes<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub rows: usize,
    pub k: usize,
}

impl<'a> Nvfp4Planes<'a> {
    /// Whether a matrix of this shape fits the layout.
    pub fn fits(rows: usize, k: usize) -> bool {
        rows > 0 && k > 0 && rows % 128 == 0 && k % 64 == 0
    }

    /// Splits a type-45 buffer into its two planes.
    ///
    /// `None` when the shape does not fit, or the buffer is shorter than the layout needs — a short
    /// buffer would otherwise read past the section.
    pub fn split(buf: &'a [u8], rows: usize, k: usize) -> Option<Self> {
        if !Self::fits(rows, k) {
            return None;
        }
        let code_bytes = rows * k / 2;
        let scale_bytes = rows * k / 16;
        if buf.len() < code_bytes + scale_bytes {
            return None;
        }
        Some(Self {
            codes: &buf[..code_bytes],
            scales: &buf[code_bytes..code_bytes + scale_bytes],
            rows,
            k,
        })
    }

    /// The byte length the layout occupies.
    pub fn byte_len(rows: usize, k: usize) -> usize {
        rows * k / 2 + rows * k / 16
    }

    /// Where a `(row, group)` scale byte sits, within the scale plane.
    #[inline]
    pub fn scale_index(&self, row: usize, group: usize) -> usize {
        ((row / 128) * (self.k / 64) + group / 4) * 512
            + (row & 31) * 16
            + ((row & 127) >> 5) * 4
            + (group & 3)
    }

    /// One row's `k` values.
    ///
    /// Note the nibble convention: the planes layout packs value `2b` and `2b + 1` into byte `b`, so
    /// consecutive values come from the two nibbles of one byte. The ggml block form packs value `j`
    /// and `j + 8` instead — see [`decode_nvfp4_block`]. Getting these two the wrong way round
    /// permutes a row's weights in pairs, which is exactly the kind of error that still produces
    /// fluent output.
    pub fn decode_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows);
        assert!(out.len() >= self.k);
        let codes = &self.codes[row * self.k / 2..(row + 1) * self.k / 2];
        for group in 0..self.k / NVFP4_GROUP_ELEMS {
            let sc = ue4m3_to_f32(self.scales[self.scale_index(row, group)]);
            let base = group * 8;
            for j in 0..8 {
                let b = codes[base + j];
                out[group * 16 + 2 * j] = decode_e2m1(b & 0x0f) * sc;
                out[group * 16 + 2 * j + 1] = decode_e2m1(b >> 4) * sc;
            }
        }
    }

    /// The whole matrix, row-major.
    pub fn decode_matrix(&self, out: &mut [f32]) {
        assert!(out.len() >= self.rows * self.k);
        for r in 0..self.rows {
            self.decode_row(r, &mut out[r * self.k..(r + 1) * self.k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_covers_the_documented_magnitudes() {
        let mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (code, want) in mags.iter().enumerate() {
            assert_eq!(decode_e2m1(code as u8), *want, "code {code}");
            assert_eq!(decode_e2m1(code as u8 | 0x8), -*want, "code {code} negated");
        }
    }

    #[test]
    fn kvalue_is_the_doubled_code() {
        for code in 0u8..8 {
            assert_eq!(kvalue_fp4(code), decode_e2m1(code) * 2.0);
        }
        assert_eq!(kvalue_fp4(8), 0.0);
        assert_eq!(kvalue_fp4(15), -12.0);
    }

    #[test]
    fn e2m1_code_rounds_to_the_nearest() {
        assert_eq!(e2m1_code(0.0), 0);
        assert_eq!(e2m1_code(0.4), 1); // nearest of {0, 0.5}
        assert_eq!(e2m1_code(0.9), 2); // nearest of {0.5, 1.0}
        assert_eq!(e2m1_code(-0.9), 2 | 8);
        assert_eq!(e2m1_code(100.0), 7); // saturated at 6
        assert_eq!(e2m1_code(-100.0), 7 | 8);
        assert_eq!(decode_e2m1(e2m1_code(2.9)), 3.0);
    }

    #[test]
    fn ue4m3_half_matches_the_reference() {
        // e = 7, m = 0 -> 1.0, halved -> 0.5.
        assert_eq!(ue4m3_to_f32_half(0x38), 0.5);
        // e = 7, m = 4 -> 1.5, halved -> 0.75.
        assert_eq!(ue4m3_to_f32_half(0x3c), 0.75);
        // The sign bit is ignored, so 0xB8 is the same as 0x38.
        assert_eq!(ue4m3_to_f32_half(0xb8), ue4m3_to_f32_half(0x38));
        // 0x00 and 0x7F both decode to zero.
        assert_eq!(ue4m3_to_f32_half(0x00), 0.0);
        assert_eq!(ue4m3_to_f32_half(0x7f), 0.0);
        // The whole form is twice the half form.
        assert_eq!(ue4m3_to_f32(0x38), 1.0);
        assert_eq!(ue4m3_to_f32(0x3c), 1.5);
        // The largest finite UE4M3 magnitude is e = 15, m = 6: 1.75 * 256 = 448, whole.
        assert_eq!(ue4m3_to_f32(0x7e), 448.0);
        assert_eq!(ue4m3_to_f32_half(0x7e), 224.0);
        // Subnormal: m * 2^-9, whole.
        assert_eq!(ue4m3_to_f32(0x01), 2f32.powi(-9));
    }

    #[test]
    fn nvfp4_block_splits_nibbles_at_eight() {
        let mut block = [0u8; NVFP4_BLOCK_BYTES];
        block[0] = 0x38; // sub-block 0 scale: 1.0 whole, 0.5 halved
        block[4] = 0x21; // low nibble code 1 (0.5), high nibble code 2 (1.0)
        let mut out = [0f32; NVFP4_BLOCK_ELEMS];
        decode_nvfp4_block(&block, &mut out);
        // Doubled code times halved scale = the real value.
        assert_eq!(out[0], 0.5); // value j = 0
        assert_eq!(out[8], 1.0); // value j + 8 = 8, in the HIGH nibble
        // Everything outside sub-block 0 has a zero scale.
        assert_eq!(out[16], 0.0);
    }

    #[test]
    fn nvfp4_block_is_the_documented_length() {
        assert_eq!(NVFP4_BLOCK_BYTES, 36);
        assert_eq!(NVFP4_BLOCK_ELEMS, 64);
    }

    #[test]
    fn expert_geometry_matches_the_pack_geometry() {
        // hidden 2048, ff 512 — the Qwen4 expert shape. The three matrices are
        // gate [512][2048] + up [512][2048] + down [2048][512], each in whole 36-byte blocks.
        let gu = 2 * 512 * (2048 / 64) * 36;
        let down = 2048 * (512 / 64) * 36;
        assert_eq!(tail_offset(2048, 512), gu + down);
        assert_eq!(tail_offset(2048, 512), 1_769_472);
        // The tail's 16 bytes make the data length.
        assert_eq!(expert_data_bytes(2048, 512), 1_769_488);
        // The MMQ stride rounds that up to a whole number of 144-byte groups.
        assert_eq!(expert_stride_bytes(2048, 512), 1_769_616);
        assert_eq!(expert_stride_bytes(2048, 512) % 144, 0);
        // The two differ, which is the whole reason both exist: a reader that uses the stride as the
        // gap between experts in the FILE reads every expert after the first at the wrong offset.
        assert_ne!(expert_data_bytes(2048, 512), expert_stride_bytes(2048, 512));
        // A blob is large enough to hold what it claims to.
        assert!(expert_data_bytes(2048, 512) > tail_offset(2048, 512));
    }

    #[test]
    fn nvfp4_blob_fills_gate_up_and_down_at_their_own_offsets() {
        // 128 x 64 gives two blocks per gate/up matrix and two for down. Mark the first block of each
        // matrix with the 0x21 code byte so a mistaken gate/up block count (the old half-count bug)
        // shows up as zeros in up or down.
        let hidden = 128usize;
        let ff = 64usize;
        let need = expert_data_bytes(hidden, ff);
        let mut blob = vec![0u8; need];
        let gate_blocks = ff * (hidden / NVFP4_BLOCK_ELEMS);
        let up_at = gate_blocks * NVFP4_BLOCK_BYTES;
        let down_at = 2 * up_at;
        for at in [0, up_at, down_at] {
            blob[at] = 0x38; // 1.0 whole / 0.5 block convention
            blob[at + 4] = 0x21; // low code 1 -> 0.5 * tail, high code 2 -> 1.0 * tail
        }
        let tail_at = need - 16;
        blob[tail_at..tail_at + 4].copy_from_slice(&2.0f32.to_le_bytes());
        blob[tail_at + 4..tail_at + 8].copy_from_slice(&3.0f32.to_le_bytes());
        blob[tail_at + 8..tail_at + 12].copy_from_slice(&5.0f32.to_le_bytes());

        let mut gate_up = vec![0f32; 2 * ff * hidden];
        let mut down = vec![0f32; hidden * ff];
        decode_nvfp4_blob(&blob, hidden, ff, &mut gate_up, &mut down);
        assert_eq!(gate_up[0], 1.0, "gate first block");
        assert_eq!(gate_up[8], 2.0);
        // Up's first block starts right after all of gate's blocks.
        let up_values = ff * hidden;
        assert_eq!(gate_up[up_values], 1.5, "up first block uses s_up");
        assert_eq!(gate_up[up_values + 8], 3.0);
        // Every value in the marked blocks is non-zero, and down reads its actual location.
        assert_eq!(down[0], 2.5, "down first block uses s_down");
        assert_eq!(down[8], 5.0);
    }

    #[test]
    fn tail_reads_three_scales() {
        let mut blob = vec![0u8; 32];
        blob[16..20].copy_from_slice(&1.5f32.to_le_bytes());
        blob[20..24].copy_from_slice(&2.5f32.to_le_bytes());
        blob[24..28].copy_from_slice(&3.5f32.to_le_bytes());
        assert_eq!(Nvfp4Tail::read(&blob), Nvfp4Tail { s_gate: 1.5, s_up: 2.5, s_down: 3.5 });
    }

    #[test]
    fn planes_interleave_adjacent_values() {
        // A 128 x 64 matrix: the smallest that fits.
        let rows = 128;
        let k = 64;
        let mut buf = vec![0u8; Nvfp4Planes::byte_len(rows, k)];
        let code_bytes = rows * k / 2;
        // Row 0, byte 0: value 0 low, value 1 high — ADJACENT, unlike the block form.
        buf[0] = 0x21;
        // Row 0, group 0 scale = 1.0.
        let p = Nvfp4Planes::split(&buf, rows, k).unwrap();
        let at = code_bytes + p.scale_index(0, 0);
        buf[at] = 0x38;
        let p = Nvfp4Planes::split(&buf, rows, k).unwrap();
        let mut row = vec![0f32; k];
        p.decode_row(0, &mut row);
        assert_eq!(row[0], 0.5, "value 0 from the low nibble");
        assert_eq!(row[1], 1.0, "value 1 from the high nibble");
        // The block form would have put value 1's nibble at index 8; assert it did NOT land there,
        // so the two conventions cannot be silently swapped.
        assert_eq!(row[8], 0.0, "the planes layout does not use the block form's j + 8 split");
        // Groups 1..3 have a zero scale, so their values vanish.
        assert_eq!(row[16], 0.0);
    }

    #[test]
    fn planes_scale_index_follows_the_tile_formula() {
        let rows = 128;
        let k = 128;
        let buf = vec![0u8; Nvfp4Planes::byte_len(rows, k)];
        let p = Nvfp4Planes::split(&buf, rows, k).unwrap();
        // Within the first tile: row 0 group 0 is byte 0.
        assert_eq!(p.scale_index(0, 0), 0);
        // Row 0 group 4 starts the next 4-group tile, 512 bytes on.
        assert_eq!(p.scale_index(0, 4), 512);
        // Row 32 group 0 is the next row-block within the tile.
        assert_eq!(p.scale_index(32, 0), 4);
        // Row 128 is the next row-block of tiles.
        assert_eq!(p.scale_index(128, 0), (k / 64) * 512);
    }

    #[test]
    fn planes_refuse_a_shape_that_does_not_fit() {
        assert!(!Nvfp4Planes::fits(64, 64), "rows must be a multiple of 128");
        assert!(!Nvfp4Planes::fits(128, 32), "k must be a multiple of 64");
        assert!(Nvfp4Planes::fits(128, 64));
        let buf = vec![0u8; 8];
        assert!(Nvfp4Planes::split(&buf, 128, 64).is_none(), "a short buffer is refused");
    }
}

