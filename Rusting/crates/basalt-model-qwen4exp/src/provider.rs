//! The typed weight view of a Qwen4-Exp `.basalt` pack.
//!
//! The container exposes sections and two text indexes; this module turns them into one validated,
//! typed view over every weight source the architecture reads:
//!
//! * the dense pool (`dense`, `dense.index`),
//! * the layer projections' int8 rows (`dense_i8`),
//! * the hyper-connection E4M3 rows (`hc_fp8`),
//! * the GGUF view (`gguf`: embeddings and the PLE table),
//! * the output head's int8 rows (`head_i8`),
//! * the routed experts (`experts`, `experts.layout`),
//! * the MTP drafter (`mtp/dense`, `mtp/dense.index`, `mtp/experts`),
//! * the DFlash 2 block drafter (`dflash2`).
//!
//! Every entry is bounds-checked once at open. Resolving a tensor returns its exact storage form
//! and decoding is done here, in one place: row-int8 (`RowI8`), FP8 rows (`Fp8Row`), the NVFP4
//! expert blobs with their FP32 `{s_gate, s_up, s_down, 0}` tail, and the GGUF block types used by
//! the pack.

use crate::geometry::{shape_of, validate_meta, ModelGeometry};
use crate::layout::check_all;
use crate::weights::WeightTable;
use basalt_container::{
    block_geometry, DenseIndex, ExpertsLayout, HcFp8Table, ModelFile, PackMeta, WeightKind,
};
use basalt_quant::{
    bf16_to_f32, decode_e4m3, decode_mxfp4_block, decode_mxfp8_block, decode_nvfp4_blob,
    decode_nvfp4_block, dequantize_iq4_nl_block, dequantize_iq4_xs_block, dequantize_q2_0_block,
    dequantize_q8_0_block, expert_data_bytes, f16_to_f32, Nvfp4Planes, Nvfp4Tail,
};
use serde_json::Value;
use std::collections::BTreeMap;

/// One int8-row matrix: `rows x cols` int8 codes followed by `rows` little-endian f32 scales.
#[derive(Debug, Clone, Copy)]
pub struct RowI8Ref<'a> {
    pub rows: usize,
    pub cols: usize,
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> RowI8Ref<'a> {
    /// Decodes the matrix row-major: `out[r * cols + c] = code as i8 as f32 * scale[r]`.
    pub fn decode(&self, out: &mut [f32]) -> Result<(), String> {
        if self.rows.checked_mul(self.cols).is_none()
            || self.codes.len() != self.rows * self.cols
            || self.scales.len() != self.rows * 4
            || out.len() < self.rows * self.cols
        {
            return Err(format!(
                "row-int8 matrix {}x{} has {} code bytes and {} scale bytes",
                self.rows,
                self.cols,
                self.codes.len(),
                self.scales.len()
            ));
        }
        for r in 0..self.rows {
            let scale = f32::from_le_bytes(self.scales[r * 4..r * 4 + 4].try_into().unwrap());
            let codes = &self.codes[r * self.cols..(r + 1) * self.cols];
            let row = &mut out[r * self.cols..(r + 1) * self.cols];
            for (o, &c) in row.iter_mut().zip(codes) {
                *o = (c as i8) as f32 * scale;
            }
        }
        Ok(())
    }
}

/// One FP8-row matrix: E4M3 codes `[rows][cols]` and one BF16 scale per row.
#[derive(Debug, Clone, Copy)]
pub struct Fp8RowRef<'a> {
    pub rows: usize,
    pub cols: usize,
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> Fp8RowRef<'a> {
    /// Decodes the matrix row-major: `out[r * cols + c] = e4m3(code) * bf16(scale[r])`.
    pub fn decode(&self, out: &mut [f32]) -> Result<(), String> {
        if self.rows.checked_mul(self.cols).is_none()
            || self.codes.len() != self.rows * self.cols
            || self.scales.len() != self.rows * 2
            || out.len() < self.rows * self.cols
        {
            return Err(format!(
                "fp8-row matrix {}x{} has {} code bytes and {} scale bytes",
                self.rows,
                self.cols,
                self.codes.len(),
                self.scales.len()
            ));
        }
        for r in 0..self.rows {
            let bits = u16::from_le_bytes(self.scales[r * 2..r * 2 + 2].try_into().unwrap());
            let scale = bf16_to_f32(bits);
            let codes = &self.codes[r * self.cols..(r + 1) * self.cols];
            let row = &mut out[r * self.cols..(r + 1) * self.cols];
            for (o, &c) in row.iter_mut().zip(codes) {
                *o = decode_e4m3(c) * scale;
            }
        }
        Ok(())
    }
}

/// A tensor from the `gguf` view. `shape` is GGUF order (axis 0 varies fastest), so
/// `cols = shape[0]` and `rows = product(shape[1..])`.
#[derive(Debug, Clone)]
pub struct GgufTensorRef<'a> {
    pub name: String,
    pub shape: Vec<u64>,
    pub type_id: u32,
    pub type_name: String,
    pub data: &'a [u8],
}

impl<'a> GgufTensorRef<'a> {
    pub fn cols(&self) -> usize {
        self.shape.first().copied().unwrap_or(1) as usize
    }

    pub fn rows(&self) -> usize {
        self.shape.iter().skip(1).product::<u64>() as usize
    }

    /// The byte layout of one GGUF block for this tensor's type.
    fn block(&self) -> Result<(usize, usize), String> {
        let (elems, bytes) = block_geometry(self.type_id)
            .ok_or_else(|| format!("gguf tensor '{}' has unsupported type {} ({})", self.name, self.type_id, self.type_name))?;
        Ok((elems as usize, bytes as usize))
    }

    /// Decodes the whole tensor row-major to `f32`.
    pub fn decode(&self) -> Result<Vec<f32>, String> {
        let n = self.rows() * self.cols();
        let mut out = vec![0.0f32; n];
        self.decode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode_into(&self, out: &mut [f32]) -> Result<(), String> {
        let n = self.rows() * self.cols();
        if out.len() < n {
            return Err(format!("gguf tensor '{}' needs {n} floats, got {}", self.name, out.len()));
        }
        match self.type_id {
            0 => {
                if self.data.len() < n * 4 {
                    return Err(format!("gguf tensor '{}' is short for F32", self.name));
                }
                for (o, c) in out[..n].iter_mut().zip(self.data.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
                Ok(())
            }
            1 => {
                if self.data.len() < n * 2 {
                    return Err(format!("gguf tensor '{}' is short for F16", self.name));
                }
                for (o, c) in out[..n].iter_mut().zip(self.data.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(())
            }
            30 => {
                if self.data.len() < n * 2 {
                    return Err(format!("gguf tensor '{}' is short for BF16", self.name));
                }
                for (o, c) in out[..n].iter_mut().zip(self.data.chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(())
            }
            _ => self.decode_blocks(&mut out[..n]),
        }
    }

    fn decode_blocks(&self, out: &mut [f32]) -> Result<(), String> {
        let (be, bb) = self.block()?;
        let n = out.len();
        if n % be != 0 || self.data.len() < n / be * bb {
            return Err(format!(
                "gguf tensor '{}' ({} values, type {}) does not hold whole blocks of {be} values / {bb} bytes",
                self.name, n, self.type_name
            ));
        }
        let mut scratch = [0.0f32; 256];
        for b in 0..n / be {
            let block = &self.data[b * bb..(b + 1) * bb];
            let dst = &mut out[b * be..(b + 1) * be];
            match self.type_id {
                8 => dequantize_q8_0_block(block, &mut scratch[..32]),
                20 => dequantize_iq4_nl_block(block, &mut scratch[..32]),
                23 => dequantize_iq4_xs_block(block, &mut scratch[..256]),
                42 => dequantize_q2_0_block(block, &mut scratch[..64]),
                39 => decode_mxfp4_block(block, &mut scratch[..32]),
                46 => decode_mxfp8_block(block, &mut scratch[..128]),
                40 => decode_nvfp4_block(block, &mut scratch[..64]),
                _ => {
                    return Err(format!(
                        "gguf tensor '{}' type {} ({}) is not supported by the CPU reference decoder",
                        self.name, self.type_id, self.type_name
                    ));
                }
            }
            dst.copy_from_slice(&scratch[..be]);
        }
        Ok(())
    }

    /// Decodes only `rows` (row indices into the tensor) into `out`, `row.len() * cols` values
    /// each. This is the PLE table's read path: the full table can be tens of gigabytes.
    pub fn decode_rows(&self, rows: &[u32], out: &mut [f32]) -> Result<(), String> {
        let cols = self.cols();
        let total_rows = self.rows();
        if out.len() < rows.len() * cols {
            return Err(format!("gguf row gather for '{}' needs {} floats", self.name, rows.len() * cols));
        }
        let (be, bb) = self.block()?;
        if cols % be != 0 {
            return Err(format!("gguf tensor '{}' ({}) row width {cols} is not whole blocks of {be}", self.name, self.type_name));
        }
        let row_bytes = cols / be * bb;
        let mut scratch = [0.0f32; 256];
        for (ri, &row) in rows.iter().enumerate() {
            let row = row as usize;
            if row >= total_rows {
                return Err(format!("gguf tensor '{}' row {row} is past {total_rows}", self.name));
            }
            let src = &self.data[row * row_bytes..(row + 1) * row_bytes];
            let dst = &mut out[ri * cols..(ri + 1) * cols];
            if matches!(self.type_id, 0 | 1 | 30) {
                match self.type_id {
                    0 => {
                        for (o, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                            *o = f32::from_le_bytes(c.try_into().unwrap());
                        }
                    }
                    1 => {
                        for (o, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                            *o = f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                        }
                    }
                    _ => {
                        for (o, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                            *o = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                        }
                    }
                }
                continue;
            }
            for b in 0..cols / be {
                let block = &src[b * bb..(b + 1) * bb];
                let d = &mut dst[b * be..(b + 1) * be];
                match self.type_id {
                    8 => dequantize_q8_0_block(block, &mut scratch[..32]),
                    20 => dequantize_iq4_nl_block(block, &mut scratch[..32]),
                    23 => dequantize_iq4_xs_block(block, &mut scratch[..256]),
                    42 => dequantize_q2_0_block(block, &mut scratch[..64]),
                    39 => decode_mxfp4_block(block, &mut scratch[..32]),
                    46 => decode_mxfp8_block(block, &mut scratch[..128]),
                    40 => decode_nvfp4_block(block, &mut scratch[..64]),
                    _ => {
                        return Err(format!(
                            "gguf tensor '{}' type {} is not supported by the CPU reference decoder",
                            self.name, self.type_id
                        ));
                    }
                }
                d.copy_from_slice(&scratch[..be]);
            }
        }
        Ok(())
    }
}

/// The kind named by an `mtp/dense.index` line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpKind {
    F32,
    Bf16,
    F16,
    Q8_0,
    Other(String),
}

/// One tensor of the MTP dense section (`mtp/dense.index` is a simple six-column file).
#[derive(Debug, Clone)]
pub struct MtpTensorRef<'a> {
    pub name: String,
    pub kind: MtpKind,
    pub rows: usize,
    pub cols: usize,
    pub offset: u64,
    pub bytes: u64,
    pub data: &'a [u8],
}

impl<'a> MtpTensorRef<'a> {
    pub fn decode(&self) -> Result<Vec<f32>, String> {
        let n = self.rows * self.cols;
        let mut out = vec![0.0f32; n];
        match self.kind {
            MtpKind::F32 => {
                if self.data.len() != n * 4 {
                    return Err(format!("mtp tensor '{}' is {} B, expected {} B", self.name, self.data.len(), n * 4));
                }
                for (o, c) in out.iter_mut().zip(self.data.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            MtpKind::Bf16 => {
                if self.data.len() != n * 2 {
                    return Err(format!("mtp tensor '{}' is {} B, expected {} B", self.name, self.data.len(), n * 2));
                }
                for (o, c) in out.iter_mut().zip(self.data.chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
            }
            MtpKind::F16 => {
                if self.data.len() != n * 2 {
                    return Err(format!("mtp tensor '{}' is {} B, expected {} B", self.name, self.data.len(), n * 2));
                }
                for (o, c) in out.iter_mut().zip(self.data.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
            }
            MtpKind::Q8_0 => {
                if self.cols % 32 != 0 || self.data.len() != n / 32 * 34 {
                    return Err(format!(
                        "mtp tensor '{}' Q8_0 is {} B for {}x{}",
                        self.name, self.data.len(), self.rows, self.cols
                    ));
                }
                for r in 0..self.rows {
                    for b in 0..self.cols / 32 {
                        let at = (r * (self.cols / 32) + b) * 34;
                        dequantize_q8_0_block(
                            &self.data[at..at + 34],
                            &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32],
                        );
                    }
                }
            }
            MtpKind::Other(ref k) => {
                return Err(format!("mtp tensor '{}' has unsupported kind '{k}'", self.name));
            }
        }
        Ok(out)
    }
}

/// One tensor of the DFlash 2 drafter (`meta.dflash2.tensors`, stored row-major).
#[derive(Debug, Clone)]
pub struct Dflash2TensorRef<'a> {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub shape: Vec<usize>,
    pub type_name: String,
    pub data: &'a [u8],
    pub scale: Option<f64>,
}

impl<'a> Dflash2TensorRef<'a> {
    pub fn decode(&self) -> Result<Vec<f32>, String> {
        let n = self.rows * self.cols;
        let mut out = vec![0.0f32; n];
        match self.type_name.as_str() {
            "F32" => {
                for (o, c) in out.iter_mut().zip(self.data.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            "BF16" => {
                for (o, c) in out.iter_mut().zip(self.data.chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
            }
            "Q8_0" => {
                if self.cols % 32 != 0 {
                    return Err(format!("dflash2 tensor '{}' Q8_0 cols {} not whole blocks", self.name, self.cols));
                }
                for r in 0..self.rows {
                    for b in 0..self.cols / 32 {
                        let at = (r * (self.cols / 32) + b) * 34;
                        dequantize_q8_0_block(
                            &self.data[at..at + 34],
                            &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32],
                        );
                    }
                }
            }
            "NVFP4_PLANES" => {
                let scale = self.scale.ok_or_else(|| format!("dflash2 tensor '{}' lacks its FP32 scale", self.name))? as f32;
                let planes = Nvfp4Planes::split(self.data, self.rows, self.cols)
                    .ok_or_else(|| format!("dflash2 tensor '{}' does not fit NVFP4_PLANES", self.name))?;
                planes.decode_matrix(&mut out);
                for v in &mut out {
                    *v *= scale;
                }
            }
            other => return Err(format!("dflash2 tensor '{}' has unsupported type '{other}'", self.name)),
        }
        Ok(out)
    }
}

/// The typed fields of `meta.dflash2` the Rust view keeps.
#[derive(Debug, Clone)]
pub struct Dflash2Config {
    pub layers: usize,
    pub block: usize,
    pub mask_token_id: i64,
    pub window: usize,
    pub causal: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
    pub target_layers: Vec<usize>,
    pub section_bytes: u64,
}

/// The DFlash 2 section and its tensor table.
#[derive(Debug, Clone)]
pub struct Dflash2View<'a> {
    pub config: Dflash2Config,
    pub section: &'a [u8],
    pub tensors: BTreeMap<String, Dflash2TensorRef<'a>>,
}

/// The routed experts section plus its parsed layout.
#[derive(Debug, Clone)]
pub struct ExpertsView<'a> {
    pub layout: ExpertsLayout,
    pub section: &'a [u8],
}

impl<'a> ExpertsView<'a> {
    /// Where an expert blob starts relative to the section and how many bytes it occupies.
    pub fn expert_span(&self, layer: i64, expert: i64) -> Result<(usize, usize), String> {
        let l = self.layout.layer(layer).ok_or_else(|| format!("experts: no layer {layer}"))?;
        if expert < 0 || expert >= self.layout.n_expert {
            return Err(format!("experts: layer {layer} expert {expert} out of range"));
        }
        let e = expert as usize;
        if self.layout.experts.iter().any(|x| x.layer == layer) {
            let mut sizes = vec![0u64; self.layout.n_expert as usize];
            for line in self.layout.experts.iter().filter(|x| x.layer == layer) {
                sizes[line.expert as usize] = line.blob_bytes;
            }
            let mut at = 0u64;
            for s in &sizes[..e] {
                at = at.checked_add(*s).ok_or_else(|| "experts: offset overflow".to_string())?;
            }
            let at = l.offset + at;
            Ok((at as usize, sizes[e] as usize))
        } else {
            let at = l.offset + (expert as u64) * l.blob_bytes;
            Ok((at as usize, l.blob_bytes as usize))
        }
    }

    pub fn type_ids(&self, layer: i64, expert: i64) -> Result<(i32, i32, i32), String> {
        let l = self.layout.layer(layer).ok_or_else(|| format!("experts: no layer {layer}"))?;
        if let Some(line) = self.layout.experts.iter().find(|x| x.layer == layer && x.expert == expert) {
            return Ok((line.gu_type, line.down_type, line.up_type));
        }
        Ok((l.gu_type, l.down_type, l.up_type))
    }

    pub fn blob(&self, layer: i64, expert: i64) -> Result<&'a [u8], String> {
        let (off, len) = self.expert_span(layer, expert)?;
        let end = off.checked_add(len).ok_or_else(|| "experts: span overflow".to_string())?;
        if end > self.section.len() {
            return Err(format!("experts: layer {layer} expert {expert} lies outside the section"));
        }
        Ok(&self.section[off..end])
    }

    /// Decodes one NVFP4 expert blob (gate, up and down) with its FP32 tail scales.
    pub fn decode_nvfp4_expert(&self, layer: i64, expert: i64, hidden: usize, ff: usize) -> Result<ExpertWeights, String> {
        let (gu, d, up) = self.type_ids(layer, expert)?;
        if gu != 40 || d != 40 || up != 40 {
            return Err(format!(
                "experts: layer {layer} expert {expert} types ({gu}, {up}, {d}) are not NVFP4 (40)"
            ));
        }
        let blob = self.blob(layer, expert)?;
        decode_nvfp4_expert(blob, hidden, ff)
            .map_err(|e| format!("experts: layer {layer} expert {expert}: {e}"))
    }
}

/// A decoded NVFP4 expert's three matrices plus its tail scales.
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    /// Gate rows then up rows: `[2 * ff][hidden]`.
    pub gate_up: Vec<f32>,
    /// Down matrix: `[hidden][ff]`.
    pub down: Vec<f32>,
    pub tail: Nvfp4Tail,
}

/// Decodes an NVFP4 expert blob ending in the FP32 tail `{s_gate, s_up, s_down, 0}`.
pub fn decode_nvfp4_expert(blob: &[u8], hidden: usize, ff: usize) -> Result<ExpertWeights, String> {
    let need = expert_data_bytes(hidden, ff);
    if blob.len() < need {
        return Err(format!("nvfp4 expert blob is {} B, needs {need} B", blob.len()));
    }
    if hidden % 64 != 0 || ff % 64 != 0 {
        return Err(format!("nvfp4 expert widths hidden={hidden} ff={ff} must be multiples of 64"));
    }
    let tail = Nvfp4Tail::read(&blob[..need]);
    let mut gate_up = vec![0.0f32; 2 * ff * hidden];
    let mut down = vec![0.0f32; hidden * ff];
    decode_nvfp4_blob(&blob[..need], hidden, ff, &mut gate_up, &mut down);
    Ok(ExpertWeights { gate_up, down, tail })
}

/// The MTP drafter sections (`mtp/dense`, `mtp/dense.index`, `mtp/experts`).
#[derive(Debug, Clone)]
pub struct MtpView<'a> {
    pub dense: &'a [u8],
    pub tensors: BTreeMap<String, MtpTensorRef<'a>>,
    pub experts: Option<&'a [u8]>,
    pub expert_blob_bytes: usize,
    pub draft_vocab: Option<&'a [u8]>,
}

impl<'a> MtpView<'a> {
    pub fn find(&self, name: &str) -> Option<&MtpTensorRef<'a>> {
        self.tensors.get(name)
    }

    /// The Q2_0 expert blob for `expert` (the MTP layer has one expert layer).
    pub fn expert_blob(&self, expert: usize) -> Result<&'a [u8], String> {
        let section = self.experts.ok_or_else(|| "mtp: the pack has no mtp/experts section".to_string())?;
        if self.expert_blob_bytes == 0 {
            return Err("mtp: expert blob size is zero".into());
        }
        let at = expert * self.expert_blob_bytes;
        if at + self.expert_blob_bytes > section.len() {
            return Err(format!("mtp: expert {expert} lies outside mtp/experts"));
        }
        Ok(&section[at..at + self.expert_blob_bytes])
    }
}

/// The storage form of a resolved tensor.
#[derive(Debug, Clone)]
pub enum WeightStorage<'a> {
    /// Plain f32 in the dense pool (already engine form).
    DenseF32(&'a [u8]),
    /// BF16 in the dense pool (2 bytes per element).
    DenseBf16(&'a [u8]),
    /// F16 in the dense pool (2 bytes per element).
    DenseF16(&'a [u8]),
    /// A dense-pool row the provider can size but not decode yet (a quantized legacy form).
    DenseLegacy {
        kind: WeightKind,
        code_bits: i32,
        data: &'a [u8],
    },
    RowI8(RowI8Ref<'a>),
    Fp8Row(Fp8RowRef<'a>),
    Gguf(GgufTensorRef<'a>),
    Mtp {
        kind: MtpKind,
        data: &'a [u8],
    },
    Dflash2(Dflash2TensorRef<'a>),
}

/// A resolved tensor: its shape (`rows x cols`, row-major) and storage form.
#[derive(Debug, Clone)]
pub struct ResolvedWeight<'a> {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub storage: WeightStorage<'a>,
}

impl<'a> ResolvedWeight<'a> {
    pub fn elements(&self) -> usize {
        self.rows * self.cols
    }

    /// Decodes the tensor row-major to `f32`.
    pub fn decode(&self) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.elements()];
        self.decode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode_into(&self, out: &mut [f32]) -> Result<(), String> {
        match &self.storage {
            WeightStorage::DenseF32(data) => {
                if data.len() < self.elements() * 4 {
                    return Err(format!("dense tensor '{}' is short for F32", self.name));
                }
                for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
                Ok(())
            }
            WeightStorage::DenseBf16(data) => {
                if data.len() < self.elements() * 2 {
                    return Err(format!("dense tensor '{}' is short for BF16", self.name));
                }
                for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(())
            }
            WeightStorage::DenseF16(data) => {
                if data.len() < self.elements() * 2 {
                    return Err(format!("dense tensor '{}' is short for F16", self.name));
                }
                for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(())
            }
            WeightStorage::DenseLegacy { code_bits, .. } => Err(format!(
                "dense tensor '{}' is in a quantized legacy form (code_bits {code_bits}) not decoded by the reference view",
                self.name
            )),
            WeightStorage::RowI8(r) => r.decode(out),
            WeightStorage::Fp8Row(r) => r.decode(out),
            WeightStorage::Gguf(g) => g.decode_into(out),
            WeightStorage::Mtp { kind, data } => {
                let n = self.elements();
                match kind {
                    MtpKind::F32 => {
                        if data.len() < n * 4 {
                            return Err(format!("mtp tensor '{}' is short for F32", self.name));
                        }
                        for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                            *o = f32::from_le_bytes(c.try_into().unwrap());
                        }
                        Ok(())
                    }
                    MtpKind::Bf16 => {
                        if data.len() < n * 2 {
                            return Err(format!("mtp tensor '{}' is short for BF16", self.name));
                        }
                        for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                            *o = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                        }
                        Ok(())
                    }
                    MtpKind::F16 => {
                        if data.len() < n * 2 {
                            return Err(format!("mtp tensor '{}' is short for F16", self.name));
                        }
                        for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                            *o = f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                        }
                        Ok(())
                    }
                    MtpKind::Q8_0 => {
                        if self.cols % 32 != 0 || data.len() < n / 32 * 34 {
                            return Err(format!("mtp tensor '{}' Q8_0 has wrong size", self.name));
                        }
                        for r in 0..self.rows {
                            for b in 0..self.cols / 32 {
                                let at = (r * (self.cols / 32) + b) * 34;
                                dequantize_q8_0_block(
                                    &data[at..at + 34],
                                    &mut out[r * self.cols + b * 32..r * self.cols + (b + 1) * 32],
                                );
                            }
                        }
                        Ok(())
                    }
                    MtpKind::Other(k) => Err(format!("mtp tensor '{}' has unsupported kind '{k}'", self.name)),
                }
            }
            WeightStorage::Dflash2(d) => {
                let v = d.decode()?;
                out.copy_from_slice(&v);
                Ok(())
            }
        }
    }

    /// Row-major matrix-vector product `y = W x`, `W` being `rows x cols`.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if x.len() < self.cols || y.len() < self.rows {
            return Err(format!("matvec '{}': got x[{}], y[{}], need {} and {}", self.name, x.len(), y.len(), self.cols, self.rows));
        }
        let w = self.decode()?;
        for r in 0..self.rows {
            let row = &w[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0f32;
            for i in 0..self.cols {
                acc += row[i] * x[i];
            }
            y[r] = acc;
        }
        Ok(())
    }
}

/// The validated, typed view of one Qwen4-Exp pack.
pub struct PackWeights<'a> {
    pub mf: &'a ModelFile,
    pub meta: PackMeta,
    pub geometry: ModelGeometry,
    pub shape_index: Option<usize>,
    pub dense_index: Option<DenseIndex>,
    pub dense_table: WeightTable,
    pub dense_i8: BTreeMap<String, RowI8Ref<'a>>,
    pub hc_fp8: BTreeMap<String, Fp8RowRef<'a>>,
    pub gguf_tensors: BTreeMap<String, GgufTensorRef<'a>>,
    pub head_i8: Option<RowI8Ref<'a>>,
    pub experts: Option<ExpertsView<'a>>,
    pub mtp: Option<MtpView<'a>>,
    pub dflash2: Option<Dflash2View<'a>>,
}

fn j_u64(v: &Value, key: &str, who: &str) -> Result<u64, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{who}: missing or non-integer '{key}'"))
}

fn j_i64(v: &Value, key: &str, who: &str) -> Result<i64, String> {
    v.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("{who}: missing or non-integer '{key}'"))
}

impl<'a> PackWeights<'a> {
    /// Opens and validates every weight source in `mf`.
    pub fn open(mf: &'a ModelFile) -> Result<Self, String> {
        let meta = PackMeta::load(mf).map_err(|e| e.to_string())?;
        let geometry = validate_meta(&meta)?;
        let shape_index = shape_of(&geometry);

        let dense_index = if mf.find("dense.index").is_some() {
            let text = std::str::from_utf8(mf.section_bytes("dense.index").map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            Some(DenseIndex::parse(text, "dense.index").map_err(|e| e.to_string())?)
        } else {
            None
        };
        let mut dense_table = if let Some(idx) = &dense_index {
            WeightTable::from_dense_index(idx)?
        } else {
            WeightTable::default()
        };
        let hc_table: HcFp8Table = meta.hc_fp8(mf).map_err(|e| e.to_string())?;
        if !hc_table.entries.is_empty() {
            dense_table.add_hc_fp8(&hc_table)?;
        }
        if dense_index.is_some() {
            check_all(&dense_table, &geometry)?;
        }

        let mut out = Self {
            mf,
            meta,
            geometry,
            shape_index,
            dense_index,
            dense_table,
            dense_i8: BTreeMap::new(),
            hc_fp8: BTreeMap::new(),
            gguf_tensors: BTreeMap::new(),
            head_i8: None,
            experts: None,
            mtp: None,
            dflash2: None,
        };
        out.load_dense_i8()?;
        out.load_hc_fp8(&hc_table)?;
        out.load_gguf()?;
        out.load_head_i8()?;
        out.load_experts()?;
        out.load_mtp()?;
        out.load_dflash2()?;
        Ok(out)
    }

    fn load_dense_i8(&mut self) -> Result<(), String> {
        let Some(rec) = self.meta.json.get("dense_i8") else { return Ok(()) };
        let section_name = rec.get("section").and_then(Value::as_str).unwrap_or("dense_i8");
        let section = self
            .mf
            .bytes(section_name)
            .ok_or_else(|| format!("meta.dense_i8 names missing section '{section_name}'"))?;
        let block = rec.get("block").and_then(Value::as_str).unwrap_or("row");
        if block != "row" {
            return Err(format!("meta.dense_i8 block is '{block}', the reference view reads 'row'"));
        }
        if let Some(scale) = rec.get("scale").and_then(Value::as_str) {
            if scale != "fp32" {
                return Err(format!("meta.dense_i8 scale is '{scale}', expected 'fp32'"));
            }
        }
        if let Some(bytes) = rec.get("bytes").and_then(Value::as_u64) {
            if bytes > section.len() as u64 {
                return Err(format!("meta.dense_i8 bytes {bytes} exceeds section {}", section.len()));
            }
        }
        let tensors = rec
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| "meta.dense_i8 has no tensors object".to_string())?;
        for (name, e) in tensors {
            let who = format!("meta.dense_i8[{name}]");
            let rows = j_u64(e, "out", &who)?;
            let cols = j_u64(e, "in", &who)?;
            let code_off = j_u64(e, "offset", &who)?;
            let scale_off = j_u64(e, "scales_offset", &who)?;
            let zeros = e.get("scales_zero").and_then(Value::as_u64).unwrap_or(0);
            if zeros != 0 {
                return Err(format!("{who}: scales_zero = {zeros} is not a dense row"));
            }
            if rows == 0 || cols == 0 || rows > usize::MAX as u64 || cols > usize::MAX as u64 {
                return Err(format!("{who}: invalid shape {rows}x{cols}"));
            }
            let code_bytes = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("{who}: code byte count overflows"))?;
            let scale_bytes = rows.checked_mul(4).ok_or_else(|| format!("{who}: scale byte count overflows"))?;
            let code_end = code_off
                .checked_add(code_bytes)
                .ok_or_else(|| format!("{who}: code range overflows"))?;
            let scale_end = scale_off
                .checked_add(scale_bytes)
                .ok_or_else(|| format!("{who}: scale range overflows"))?;
            if code_end > section.len() as u64 || scale_end > section.len() as u64 {
                return Err(format!("{who}: lies outside the {}-byte section", section.len()));
            }
            if let Some(r) = self.dense_table.find(name) {
                // Most dense_i8 rows replace a shape-only dense-index row, but some (the QSA
                // indexer projections in the real pack) still have a BF16 dense-pool copy as well.
                // Either way the shape must agree and the int8 row takes resolution priority.
                if r.ne0 != cols as i64 || r.ne1 != rows as i64 || (r.code_bits != 0 && r.code_bits != 8) {
                    return Err(format!(
                        "{who}: dense index row is {}x{} code_bits {}, dense_i8 says {rows}x{cols}",
                        r.ne1, r.ne0, r.code_bits
                    ));
                }
            } else if self.dense_index.is_some() && !name.starts_with("mtp.") {
                return Err(format!("dense_i8: {name} is not in the dense index"));
            }
            let rows = rows as usize;
            let cols = cols as usize;
            self.dense_i8.insert(
                name.clone(),
                RowI8Ref {
                    rows,
                    cols,
                    codes: &section[code_off as usize..code_end as usize],
                    scales: &section[scale_off as usize..scale_end as usize],
                },
            );
        }
        Ok(())
    }

    fn load_hc_fp8(&mut self, table: &HcFp8Table) -> Result<(), String> {
        for e in &table.entries {
            let codes = self
                .mf
                .range_slice(&e.code_range())
                .map_err(|err| format!("hc_fp8[{}]: {err}", e.name))?;
            let scales = self
                .mf
                .range_slice(&e.scale_range())
                .map_err(|err| format!("hc_fp8[{}]: {err}", e.name))?;
            if let Some(r) = self.dense_table.find(&e.name) {
                if r.ne0 != e.cols as i64 || r.ne1 != e.rows as i64 {
                    return Err(format!(
                        "hc_fp8[{}]: dense index says {}x{}, hc_fp8 says {}x{}",
                        e.name, r.ne1, r.ne0, e.rows, e.cols
                    ));
                }
            }
            self.hc_fp8.insert(
                e.name.clone(),
                Fp8RowRef { rows: e.rows as usize, cols: e.cols as usize, codes, scales },
            );
        }
        Ok(())
    }

    fn load_gguf(&mut self) -> Result<(), String> {
        let Some(tensors) = self.meta.json.get("tensors").and_then(Value::as_object) else { return Ok(()) };
        for (name, t) in tensors {
            let who = format!("meta.tensors[{name}]");
            let obj = t.as_object().ok_or_else(|| format!("{who} is not an object"))?;
            let type_id = j_u64(t, "type_id", &who)?;
            if type_id > u32::MAX as u64 {
                return Err(format!("{who}: type_id out of range"));
            }
            let type_id = type_id as u32;
            let shape_arr = t
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{who}: missing shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(d.as_u64().ok_or_else(|| format!("{who}: invalid shape dimension"))?);
            }
            if shape.is_empty() {
                return Err(format!("{who}: empty shape"));
            }
            let section_name = obj.get("section").and_then(Value::as_str).unwrap_or("gguf");
            let section = self
                .mf
                .bytes(section_name)
                .ok_or_else(|| format!("{who}: missing section '{section_name}'"))?;
            let off = j_u64(t, "offset", &who)?;
            let elems: u64 = shape.iter().product();
            let (be, bb) = block_geometry(type_id).ok_or_else(|| format!("{who}: unknown GGUF type {type_id}"))?;
            if elems % be != 0 {
                return Err(format!("{who}: {elems} values is not whole blocks of {be}"));
            }
            let need = elems / be * bb;
            if let Some(declared) = t.get("bytes").and_then(Value::as_u64) {
                if declared != need {
                    return Err(format!("{who}: record says {declared} B, type {type_id} needs {need} B"));
                }
            }
            let end = off.checked_add(need).ok_or_else(|| format!("{who}: range overflows"))?;
            if end > section.len() as u64 {
                return Err(format!("{who}: lies outside the {}-byte section", section.len()));
            }
            self.gguf_tensors.insert(
                name.clone(),
                GgufTensorRef {
                    name: name.clone(),
                    shape,
                    type_id,
                    type_name: basalt_container::ggml_type_name(type_id).to_string(),
                    data: &section[off as usize..end as usize],
                },
            );
        }
        Ok(())
    }

    fn load_head_i8(&mut self) -> Result<(), String> {
        let Some(rec) = self.meta.json.get("head_i8") else { return Ok(()) };
        let section_name = rec.get("section").and_then(Value::as_str).unwrap_or("head_i8");
        let section = self
            .mf
            .bytes(section_name)
            .ok_or_else(|| format!("meta.head_i8 names missing section '{section_name}'"))?;
        let rows = j_u64(rec, "out", "meta.head_i8")?;
        let cols = j_u64(rec, "in", "meta.head_i8")?;
        let scale_off = j_u64(rec, "scales_offset", "meta.head_i8")?;
        let scale = rec.get("scale").and_then(Value::as_str).unwrap_or("fp32");
        if scale != "fp32" {
            return Err(format!("meta.head_i8 scale is '{scale}', expected 'fp32'"));
        }
        if rows == 0 || cols == 0 {
            return Err("meta.head_i8 has a zero dimension".into());
        }
        let code_bytes = rows.checked_mul(cols).ok_or_else(|| "meta.head_i8 codes overflow".to_string())?;
        let scale_bytes = rows.checked_mul(4).ok_or_else(|| "meta.head_i8 scales overflow".to_string())?;
        let scale_end = scale_off
            .checked_add(scale_bytes)
            .ok_or_else(|| "meta.head_i8 scale range overflows".to_string())?;
        if code_bytes > section.len() as u64 || scale_end > section.len() as u64 {
            return Err(format!("meta.head_i8 lies outside the {}-byte section", section.len()));
        }
        if let Some(r) = self.dense_table.find("output.weight") {
            if r.ne0 != cols as i64 || r.ne1 != rows as i64 || r.code_bits != 8 || !r.shape_only {
                return Err(format!(
                    "head_i8: dense index output.weight is {}x{} code_bits {} shape_only {}",
                    r.ne1, r.ne0, r.code_bits, r.shape_only
                ));
            }
        }
        self.head_i8 = Some(RowI8Ref {
            rows: rows as usize,
            cols: cols as usize,
            codes: &section[..code_bytes as usize],
            scales: &section[scale_off as usize..scale_end as usize],
        });
        Ok(())
    }

    fn load_experts(&mut self) -> Result<(), String> {
        let Some(layout_bytes) = self.mf.bytes("experts.layout") else { return Ok(()) };
        let text = std::str::from_utf8(layout_bytes).map_err(|e| e.to_string())?;
        let layout = ExpertsLayout::parse(text, "experts.layout").map_err(|e| e.to_string())?;
        let section = self
            .mf
            .bytes("experts")
            .ok_or_else(|| "experts.layout exists but the experts section is missing".to_string())?;
        if (section.len() as u64) > layout.total && layout.total == 0 {
            return Err("experts.layout has zero total bytes".into());
        }
        if (section.len() as u64) < layout.total {
            return Err(format!(
                "experts: section is {} B but the layout totals {} B",
                section.len(),
                layout.total
            ));
        }
        if !self.geometry.dense() {
            let hidden = self.geometry.n_embd as usize;
            let ff = self.geometry.n_ff as usize;
            for l in &layout.layers {
                if l.gu_type == 40 {
                    let want = expert_data_bytes(hidden, ff) as u64;
                    if l.blob_bytes != want {
                        return Err(format!(
                            "experts: layer {} NVFP4 blob is {} B, hidden {hidden} x ff {ff} needs {want} B",
                            l.layer, l.blob_bytes
                        ));
                    }
                }
            }
        }
        let layout = layout;
        self.experts = Some(ExpertsView { layout, section });
        Ok(())
    }

    fn load_mtp(&mut self) -> Result<(), String> {
        let Some(idx_bytes) = self.mf.bytes("mtp/dense.index") else { return Ok(()) };
        let dense = self
            .mf
            .bytes("mtp/dense")
            .ok_or_else(|| "mtp/dense.index exists but mtp/dense is missing".to_string())?;
        let text = std::str::from_utf8(idx_bytes).map_err(|e| e.to_string())?;
        let mut tensors = BTreeMap::new();
        for (lineno, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 6 {
                return Err(format!("mtp/dense.index: line {} has {} fields, expected 6", lineno + 1, f.len()));
            }
            let rows: usize = f[2].parse().map_err(|_| format!("mtp/dense.index: bad rows at line {}", lineno + 1))?;
            let cols: usize = f[3].parse().map_err(|_| format!("mtp/dense.index: bad cols at line {}", lineno + 1))?;
            let off: u64 = f[4].parse().map_err(|_| format!("mtp/dense.index: bad offset at line {}", lineno + 1))?;
            let bytes: u64 = f[5].parse().map_err(|_| format!("mtp/dense.index: bad bytes at line {}", lineno + 1))?;
            let end = off.checked_add(bytes).ok_or_else(|| "mtp/dense.index: range overflow".to_string())?;
            if end > dense.len() as u64 {
                return Err(format!("mtp/dense.index: {} lies outside mtp/dense", f[0]));
            }
            let kind = match f[1] {
                "f32" => MtpKind::F32,
                "bf16" => MtpKind::Bf16,
                "f16" => MtpKind::F16,
                "q8_0" => MtpKind::Q8_0,
                other => MtpKind::Other(other.to_string()),
            };
            tensors.insert(
                f[0].to_string(),
                MtpTensorRef {
                    name: f[0].to_string(),
                    kind,
                    rows,
                    cols,
                    offset: off,
                    bytes,
                    data: &dense[off as usize..end as usize],
                },
            );
        }
        let experts = self.mf.bytes("mtp/experts");
        let mut expert_blob_bytes = 0usize;
        if experts.is_some() && !self.geometry.dense() {
            let hidden = self.geometry.n_embd as usize;
            let ff = self.geometry.n_ff as usize;
            // q2_0: 64 values in 18 bytes, three matrices of hidden*ff values.
            let per_matrix = hidden * ff * 18 / 64;
            expert_blob_bytes = 3 * per_matrix;
            let section = experts.unwrap();
            let want = expert_blob_bytes * self.geometry.n_expert as usize;
            if want > 0 && section.len() < want {
                return Err(format!("mtp/experts is {} B, {} experts need {want} B", section.len(), self.geometry.n_expert));
            }
        } else if let Some(section) = experts {
            // A dense pack has no routed experts; keep the section visible without a blob size.
            let _ = section;
        }
        let draft_vocab = self.mf.bytes("mtp/draft_vocab");
        self.mtp = Some(MtpView { dense, tensors, experts, expert_blob_bytes, draft_vocab });
        Ok(())
    }

    fn load_dflash2(&mut self) -> Result<(), String> {
        let Some(rec) = self.meta.json.get("dflash2") else { return Ok(()) };
        let section_name = rec.get("section").and_then(Value::as_str).unwrap_or("dflash2");
        let section = self
            .mf
            .bytes(section_name)
            .ok_or_else(|| format!("meta.dflash2 names missing section '{section_name}'"))?;
        let config = Dflash2Config {
            layers: j_u64(rec, "layers", "meta.dflash2")? as usize,
            block: j_u64(rec, "block", "meta.dflash2")? as usize,
            mask_token_id: j_i64(rec, "mask_token_id", "meta.dflash2")?,
            window: j_u64(rec, "window", "meta.dflash2")? as usize,
            causal: rec.get("causal").and_then(Value::as_bool).unwrap_or(false),
            heads: j_u64(rec, "heads", "meta.dflash2")? as usize,
            kv_heads: j_u64(rec, "kv_heads", "meta.dflash2")? as usize,
            head_dim: j_u64(rec, "head_dim", "meta.dflash2")? as usize,
            ff: j_u64(rec, "ff", "meta.dflash2")? as usize,
            rope_theta: rec.get("rope_theta").and_then(Value::as_f64).unwrap_or(0.0),
            eps: rec.get("eps").and_then(Value::as_f64).unwrap_or(0.0),
            conv_group: j_u64(rec, "conv_group", "meta.dflash2")? as usize,
            rank: j_u64(rec, "rank", "meta.dflash2")? as usize,
            top_k: j_u64(rec, "top_k", "meta.dflash2")? as usize,
            target_layers: rec
                .get("target_layers")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect())
                .unwrap_or_default(),
            section_bytes: section.len() as u64,
        };
        let tensors_json = rec
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| "meta.dflash2 has no tensor table".to_string())?;
        let mut tensors = BTreeMap::new();
        for (name, t) in tensors_json {
            let who = format!("meta.dflash2.tensors[{name}]");
            let shape_arr = t
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{who}: missing shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(d.as_u64().ok_or_else(|| format!("{who}: bad shape"))? as usize);
            }
            if shape.is_empty() || shape.iter().any(|&d| d == 0) {
                return Err(format!("{who}: invalid shape"));
            }
            let off = j_u64(t, "offset", &who)?;
            let bytes = j_u64(t, "bytes", &who)?;
            let type_name = t.get("type").and_then(Value::as_str).unwrap_or("BF16").to_string();
            let elems: usize = shape.iter().product();
            let want: u64 = match type_name.as_str() {
                "F32" => elems as u64 * 4,
                "BF16" => elems as u64 * 2,
                "Q8_0" => {
                    if elems % 32 != 0 {
                        return Err(format!("{who}: Q8_0 element count {elems} is not whole blocks"));
                    }
                    elems as u64 / 32 * 34
                }
                "NVFP4_PLANES" => {
                    if elems % 64 != 0 {
                        return Err(format!("{who}: NVFP4_PLANES element count {elems} is not whole blocks"));
                    }
                    elems as u64 / 64 * 36
                }
                other => return Err(format!("{who}: unsupported type '{other}'")),
            };
            if bytes != want {
                return Err(format!("{who}: record says {bytes} B, {type_name} needs {want} B"));
            }
            let end = off.checked_add(bytes).ok_or_else(|| format!("{who}: range overflows"))?;
            if end > section.len() as u64 {
                return Err(format!("{who}: lies outside the {}-byte section", section.len()));
            }
            let (rows, cols) = if shape.len() == 2 {
                (shape[0], shape[1])
            } else {
                (elems / shape[shape.len() - 1], shape[shape.len() - 1])
            };
            let scale = t.get("scale").and_then(Value::as_f64);
            if type_name == "NVFP4_PLANES" && scale.is_none() {
                return Err(format!("{who}: NVFP4_PLANES tensor lacks its FP32 scale"));
            }
            tensors.insert(
                name.clone(),
                Dflash2TensorRef {
                    name: name.clone(),
                    rows,
                    cols,
                    shape: shape.clone(),
                    type_name,
                    data: &section[off as usize..end as usize],
                    scale,
                },
            );
        }
        self.dflash2 = Some(Dflash2View { config, section, tensors });
        Ok(())
    }

    /// Resolves a tensor name against every source in load priority order.
    pub fn resolve(&self, name: &str) -> Result<ResolvedWeight<'a>, String> {
        // A tensor present in the dense pool as real (non-shape-only) data is served from that copy
        // even when dense_i8 also carries an int8 version: the real pack's QSA indexer projections
        // are the case, and the decode path reads their BF16 dense copy.
        let dense_real = self
            .dense_table
            .find(name)
            .is_some_and(|m| !m.shape_only && m.code_bits == 0);
        if !dense_real {
            if let Some(r) = self.dense_i8.get(name) {
                return Ok(ResolvedWeight {
                    name: name.to_string(),
                    rows: r.rows,
                    cols: r.cols,
                    storage: WeightStorage::RowI8(*r),
                });
            }
        }
        if let Some(r) = self.hc_fp8.get(name) {
            return Ok(ResolvedWeight {
                name: name.to_string(),
                rows: r.rows,
                cols: r.cols,
                storage: WeightStorage::Fp8Row(*r),
            });
        }
        if name == "output.weight" {
            if let Some(r) = self.head_i8 {
                return Ok(ResolvedWeight {
                    name: name.to_string(),
                    rows: r.rows,
                    cols: r.cols,
                    storage: WeightStorage::RowI8(r),
                });
            }
        }
        if let Some(meta) = self.dense_table.find(name) {
            if !meta.shape_only && meta.code_bits == 0 {
                let section = self
                    .mf
                    .bytes("dense")
                    .ok_or_else(|| "dense.index rows exist but the dense section is missing".to_string())?;
                let end = meta
                    .src_off
                    .checked_add(meta.src_bytes)
                    .ok_or_else(|| format!("dense tensor '{name}' range overflows"))?;
                if end > section.len() as u64 {
                    return Err(format!("dense tensor '{name}' lies outside the dense section"));
                }
                let data = &section[meta.src_off as usize..end as usize];
                let rows = if meta.ne1 > 0 { meta.ne1 as usize } else { 1 };
                let cols = meta.ne0 as usize;
                let storage = match meta.kind {
                    WeightKind::F32 => WeightStorage::DenseF32(data),
                    WeightKind::Bf16InF32 if meta.raw16 => WeightStorage::DenseBf16(data),
                    WeightKind::Bf16InF32 => return Err(format!("dense tensor '{name}' is a promoted BF16-in-F32 row not decoded by the reference view")),
                    WeightKind::F16InF32 if meta.raw16 => WeightStorage::DenseF16(data),
                    WeightKind::F16InF32 => return Err(format!("dense tensor '{name}' is a promoted F16-in-F32 row not decoded by the reference view")),
                    WeightKind::Verbatim => {
                        return Err(format!("dense tensor '{name}' is an unquantized Verbatim row not decoded by the reference view"));
                    }
                };
                return Ok(ResolvedWeight { name: name.to_string(), rows, cols, storage });
            }
            if !meta.shape_only && meta.code_bits != 0 {
                let section = self
                    .mf
                    .bytes("dense")
                    .ok_or_else(|| "dense.index rows exist but the dense section is missing".to_string())?;
                let end = meta
                    .src_off
                    .checked_add(meta.src_bytes)
                    .ok_or_else(|| format!("dense tensor '{name}' range overflows"))?;
                if end > section.len() as u64 {
                    return Err(format!("dense tensor '{name}' lies outside the dense section"));
                }
                let rows = if meta.ne1 > 0 { meta.ne1 as usize } else { 1 };
                let cols = meta.ne0 as usize;
                return Ok(ResolvedWeight {
                    name: name.to_string(),
                    rows,
                    cols,
                    storage: WeightStorage::DenseLegacy {
                        kind: meta.kind,
                        code_bits: meta.code_bits,
                        data: &section[meta.src_off as usize..end as usize],
                    },
                });
            }
        }
        if let Some(g) = self.gguf_tensors.get(name) {
            return Ok(ResolvedWeight {
                name: name.to_string(),
                rows: g.rows(),
                cols: g.cols(),
                storage: WeightStorage::Gguf(g.clone()),
            });
        }
        if let Some(mtp) = &self.mtp {
            if let Some(t) = mtp.find(name) {
                return Ok(ResolvedWeight {
                    name: name.to_string(),
                    rows: t.rows,
                    cols: t.cols,
                    storage: WeightStorage::Mtp { kind: t.kind.clone(), data: t.data },
                });
            }
        }
        if let Some(d) = &self.dflash2 {
            if let Some(t) = d.tensors.get(name) {
                return Ok(ResolvedWeight {
                    name: name.to_string(),
                    rows: t.rows,
                    cols: t.cols,
                    storage: WeightStorage::Dflash2(t.clone()),
                });
            }
        }
        Err(format!("tensor '{name}' is not present in this pack's weight view"))
    }

    /// Reads specific rows of a GGUF table (the PLE table's row gather path).
    pub fn gguf_rows(&self, name: &str, rows: &[u32], out: &mut [f32]) -> Result<(), String> {
        let t = self
            .gguf_tensors
            .get(name)
            .ok_or_else(|| format!("gguf tensor '{name}' is not in this pack"))?;
        t.decode_rows(rows, out)
    }

    /// Decodes a whole resolved tensor to row-major f32.
    pub fn load_f32(&self, name: &str) -> Result<(usize, usize, Vec<f32>), String> {
        let w = self.resolve(name)?;
        let data = w.decode()?;
        Ok((w.rows, w.cols, data))
    }
}

/// Computes the MTP Q2_0 expert blob size for `hidden`, `ff` (three `hidden x ff` matrices, 64
/// values in 18 bytes each).
pub fn q2_blob_bytes(hidden: usize, ff: usize) -> usize {
    3 * (hidden * ff * 18 / 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use basalt_quant::{decode_nvfp4_block, Nvfp4Tail};

    #[test]
    fn row_i8_decodes_codes_times_row_scale() {
        let codes = [0u8, 1, 0xff, 2];
        let scales = [2.0f32, -0.5f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let r = RowI8Ref { rows: 2, cols: 2, codes: &codes, scales: &scales };
        let mut out = [0f32; 4];
        r.decode(&mut out).unwrap();
        assert_eq!(out, [0.0, 2.0, 0.5, -1.0]);
    }

    #[test]
    fn fp8_row_decodes_e4m3_times_bf16_scale() {
        let codes = [0x38, 0xb8, 0x00, 0x7e]; // 1, -1, 0, 448
        let scales = [0x3f80u16, 0x4000u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let r = Fp8RowRef { rows: 2, cols: 2, codes: &codes, scales: &scales };
        let mut out = [0f32; 4];
        r.decode(&mut out).unwrap();
        assert_eq!(out, [1.0, -1.0, 0.0, 896.0]);
    }

    #[test]
    fn nvfp4_expert_blob_decodes_tail_scales() {
        let hidden = 64;
        let ff = 64;
        let need = expert_data_bytes(hidden, ff);
        let mut blob = vec![0u8; need];
        // One block of gate: scale 0x38 (1.0 whole = 0.5 in the block convention), code bytes with low/high nibbles 1/2 (doubled codes 1/2).
        blob[0] = 0x38;
        blob[4] = 0x21;
        let down_at = 2 * ff * (hidden / 64) * 36;
        blob[down_at] = 0x38;
        blob[down_at + 4] = 0x21;
        let tail_at = need - 16;
        blob[tail_at..tail_at + 4].copy_from_slice(&2.0f32.to_le_bytes());
        blob[tail_at + 4..tail_at + 8].copy_from_slice(&3.0f32.to_le_bytes());
        blob[tail_at + 8..tail_at + 12].copy_from_slice(&5.0f32.to_le_bytes());
        let ex = decode_nvfp4_expert(&blob, hidden, ff).unwrap();
        assert_eq!(ex.tail, Nvfp4Tail { s_gate: 2.0, s_up: 3.0, s_down: 5.0 });
        // Block form: half scale 0.5 * code 1 * tail 2 = 1; high nibble code 2 -> 2.
        assert_eq!(ex.gate_up[0], 1.0);
        assert_eq!(ex.gate_up[8], 2.0);
        assert_eq!(ex.down[0], 2.5);
        assert_eq!(ex.down[8], 5.0);
        let mut scratch = [0f32; 64];
        decode_nvfp4_block(&blob[down_at..down_at + 36], &mut scratch);
        assert_eq!(ex.down[0], scratch[0] * 5.0);
    }

    #[test]
    fn q2_blob_matches_the_mtp_expert_size() {
        assert_eq!(q2_blob_bytes(2048, 512), 884_736);
    }
}





