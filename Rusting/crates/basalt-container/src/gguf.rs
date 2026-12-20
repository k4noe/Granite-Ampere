//! The GGUF reader, and the view of it the `.basalt` container serves.
//!
//! Two ways in:
//!
//! * [`GgufFile::open`] reads a real GGUF v3 file — header, metadata KV, tensor directory.
//! * [`VirtualGguf`] answers the same questions from a `.basalt`'s `meta` section: `gguf_kv` holds
//!   the source GGUF's metadata and `tensors` holds each tensor's type, shape and offset. The
//!   offsets are already absolute file offsets, so a reader that reads GGUF tensors in place reads
//!   them from the `.basalt` unchanged.
//!
//! Both hand out the same [`TensorInfo`] shape, so a loader written against one works with the
//! other. The block geometry table is byte-for-byte the one in `include/basalt/artifact/gguf_reader.hpp`.

use crate::format::{ContainerError, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// GGUF's magic, little-endian.
pub const GGUF_MAGIC: u32 = 0x4655_4747;

/// The ggml type ids this engine names. A type absent here is still readable when
/// [`block_geometry`] knows its layout; the name is only for reports.
pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        44 => "F8_E4M3",
        45 => "NVFP4_PLANES",
        46 => "MXFP8",
        // EXL3 mul1 experts: 160 + 2 K
        162 => "EXL3_1",
        163 => "EXL3_1_5",
        164 => "EXL3_2",
        165 => "EXL3_2_5",
        166 => "EXL3_3",
        167 => "EXL3_3_5",
        168 => "EXL3_4",
        170 => "EXL3_5",
        172 => "EXL3_6",
        174 => "EXL3_7",
        176 => "EXL3_8",
        // EXL3 n-gram rows: 180 + K
        181 => "EXL3R_1",
        182 => "EXL3R_2",
        183 => "EXL3R_3",
        184 => "EXL3R_4",
        185 => "EXL3R_5",
        186 => "EXL3R_6",
        187 => "EXL3R_7",
        188 => "EXL3R_8",
        192..=212 => "STQ_P1",
        _ => "?",
    }
}

/// Block geometry: `(elements per block, bytes per block)`.
///
/// `None` for a type this engine does not know how to size, which is a refusal rather than a guess:
/// a wrong block size computes a wrong tensor length and reads the wrong bytes.
///
/// Note that NVFP4 (40) is 64 values in 36 bytes here — the GGUF *storage* block. The pack's
/// `experts` blobs use the 16-value UE4M3 group layout instead, which the quant crate decodes.
pub fn block_geometry(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 => (1, 4),    // F32
        1 | 30 => (1, 2), // F16, BF16
        2 => (32, 18),  // Q4_0
        3 => (32, 20),  // Q4_1
        6 => (32, 22),  // Q5_0
        7 => (32, 24),  // Q5_1
        8 => (32, 34),  // Q8_0
        9 => (32, 36),  // Q8_1
        10 => (256, 84),   // Q2_K
        11 => (256, 110),  // Q3_K
        12 => (256, 144),  // Q4_K
        13 => (256, 176),  // Q5_K
        14 => (256, 210),  // Q6_K
        15 => (256, 292),  // Q8_K
        16 => (256, 66),   // IQ2_XXS
        17 => (256, 74),   // IQ2_XS
        18 => (256, 98),   // IQ3_XXS
        19 => (256, 50),   // IQ1_S
        20 => (32, 18),    // IQ4_NL
        21 => (256, 110),  // IQ3_S
        22 => (256, 82),   // IQ2_S
        23 => (256, 136),  // IQ4_XS
        24 => (1, 1),      // I8: raw bytes
        29 => (256, 56),   // IQ1_M
        39 => (32, 17),    // MXFP4: 1 E8M0 scale + 16 packed E2M1 bytes per 32 values
        40 => (64, 36),    // NVFP4
        42 => (64, 18),    // Q2_0
        44 => (1, 1),      // F8_E4M3: its FP32 tensor scale is a separate `<name>.scale`
        45 => (64, 36),    // NVFP4_PLANES: a code plane then tiled scales
        46 => (128, 132),  // MXFP8: four 32-value sub-blocks (4 UE8M0 scales + 128 E4M3 codes)
        181..=188 => (160, 2 + 20 * (t as u64 - 180)), // EXL3 n-gram row: fp16 scale + 160 steps of K bits
        _ => return None,
    })
}

/// One tensor of a GGUF or of a `.basalt`'s `gguf` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dimension 0 varies fastest.
    pub shape: Vec<u64>,
    pub type_id: u32,
    /// Absolute file offset.
    pub offset: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn type_name(&self) -> &'static str {
        ggml_type_name(self.type_id)
    }

    /// The tensor's byte length, from its element count and the type's block geometry.
    ///
    /// `None` when the type's layout is unknown, or when a dimension is not a whole number of
    /// blocks — both mean the tensor cannot be read as this type.
    pub fn byte_len(&self) -> Option<u64> {
        let (elems, bytes) = block_geometry(self.type_id)?;
        let n = self.elements();
        if elems == 1 {
            return Some(n * bytes);
        }
        if n % elems != 0 {
            return None;
        }
        Some(n / elems * bytes)
    }
}

/// A metadata value. Mirrors `MetaValue` in the C++ reader.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    /// The value as an unsigned integer, the way the C++ reader's `u` field is read by loaders.
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Self::U8(v) => *v as u64,
            Self::U16(v) => *v as u64,
            Self::U32(v) => *v as u64,
            Self::U64(v) => *v,
            Self::I8(v) => *v as u64,
            Self::I16(v) => *v as u64,
            Self::I32(v) => *v as u64,
            Self::I64(v) => *v as u64,
            Self::Bool(v) => *v as u64,
            _ => return None,
        })
    }

    pub fn as_i64(&self) -> Option<i64> {
        Some(match self {
            Self::I8(v) => *v as i64,
            Self::I16(v) => *v as i64,
            Self::I32(v) => *v as i64,
            Self::I64(v) => *v,
            Self::U8(v) => *v as i64,
            Self::U16(v) => *v as i64,
            Self::U32(v) => *v as i64,
            Self::U64(v) => *v as i64,
            Self::Bool(v) => *v as i64,
            _ => return None,
        })
    }

    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            Self::F32(v) => *v as f64,
            Self::F64(v) => *v,
            other => return other.as_i64().map(|i| i as f64),
        })
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            other => other.as_u64().map(|u| u != 0),
        }
    }
}

/// A GGUF's metadata and tensor directory, however it was reached.
#[derive(Debug, Default, Clone)]
pub struct GgufMeta {
    pub kv: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufMeta {
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.kv.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(MetaValue::as_str)
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// A GGUF file opened from disk.
#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    meta: GgufMeta,
    map: memmap2::Mmap,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let file = std::fs::File::open(path).map_err(|source| ContainerError::Open {
            path: shown.clone(),
            source,
        })?;
        // SAFETY: read-only, and the map outlives every borrow handed out below.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|source| ContainerError::Open {
            path: shown.clone(),
            source,
        })?;
        let meta = parse_gguf_header(&map, &shown)?;
        Ok(Self { path: path.to_path_buf(), meta, map })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn meta(&self) -> &GgufMeta {
        &self.meta
    }

    pub fn map(&self) -> &[u8] {
        &self.map
    }

    /// The tensor's bytes.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.meta.find(name).ok_or_else(|| ContainerError::MissingSection {
            path: self.path.display().to_string(),
            section: name.to_string(),
        })?;
        let n = t.byte_len().ok_or_else(|| ContainerError::Meta {
            path: self.path.display().to_string(),
            detail: format!("{}: cannot size a type {} tensor", name, t.type_id),
        })?;
        let end = t.offset.checked_add(n).ok_or_else(|| ContainerError::Meta {
            path: self.path.display().to_string(),
            detail: format!("{name}: offset overflows"),
        })?;
        self.map.get(t.offset as usize..end as usize).ok_or_else(|| ContainerError::Meta {
            path: self.path.display().to_string(),
            detail: format!("{name}: runs past the end of the file"),
        })
    }
}

/// A bounds-checked little-endian cursor over the header region.
///
/// Every read is checked, so a truncated or corrupt file produces a precise error rather than a
/// panic — the same contract as the C++ reader's `Cursor`.
struct Cursor<'a> {
    base: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(base: &'a [u8]) -> Self {
        Self { base, pos: 0 }
    }

    fn need(&self, n: usize) -> Result<()> {
        if n > self.base.len() - self.pos {
            return Err(ContainerError::Meta {
                path: String::new(),
                detail: "GGUF: unexpected end of file in header".into(),
            });
        }
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.need(n)?;
        let s = &self.base[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let raw = self.take(n)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}

/// GGUF metadata value type ids.
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

fn read_value(c: &mut Cursor<'_>, ty: u32, shown: &str) -> Result<MetaValue> {
    let wrap = |detail: String| ContainerError::Meta { path: shown.to_string(), detail };
    Ok(match ty {
        GGUF_TYPE_UINT8 => MetaValue::U8(c.u8()?),
        GGUF_TYPE_INT8 => MetaValue::I8(c.i8()?),
        GGUF_TYPE_UINT16 => MetaValue::U16(c.u16()?),
        GGUF_TYPE_INT16 => MetaValue::I16(c.i16()?),
        GGUF_TYPE_UINT32 => MetaValue::U32(c.u32()?),
        GGUF_TYPE_INT32 => MetaValue::I32(c.i32()?),
        GGUF_TYPE_FLOAT32 => MetaValue::F32(c.f32()?),
        GGUF_TYPE_BOOL => MetaValue::Bool(c.u8()? != 0),
        GGUF_TYPE_STRING => MetaValue::String(c.string()?),
        GGUF_TYPE_UINT64 => MetaValue::U64(c.u64()?),
        GGUF_TYPE_INT64 => MetaValue::I64(c.i64()?),
        GGUF_TYPE_FLOAT64 => MetaValue::F64(c.f64()?),
        GGUF_TYPE_ARRAY => {
            let elem_ty = c.u32()?;
            let n = c.u64()? as usize;
            // A tokenizer vocabulary array is ~250k strings; the length is trusted only as far as
            // the cursor can actually back it, so a corrupt count fails here rather than allocating.
            let mut items = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                items.push(read_value(c, elem_ty, shown)?);
            }
            MetaValue::Array(items)
        }
        other => return Err(wrap(format!("GGUF: unknown metadata value type {other}"))),
    })
}

/// Parses a GGUF header, metadata and tensor directory.
pub fn parse_gguf_header(map: &[u8], shown: &str) -> Result<GgufMeta> {
    let wrap = |detail: String| ContainerError::Meta { path: shown.to_string(), detail };
    let mut c = Cursor::new(map);

    let magic = c.u32()?;
    if magic != GGUF_MAGIC {
        return Err(wrap(format!("not a GGUF file (magic {magic:#010x})")));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(wrap(format!("GGUF version {version}, this reader reads version 3")));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;

    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        let value = read_value(&mut c, ty, shown)?;
        kv.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(n_tensors.min(1 << 20) as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let n_dims = c.u32()?;
        if n_dims > 4 {
            return Err(wrap(format!("{name}: {n_dims} dimensions")));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(c.u64()?);
        }
        let type_id = c.u32()?;
        let offset = c.u64()?;
        tensors.push(TensorInfo { name, shape, type_id, offset });
    }

    Ok(GgufMeta { kv, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_the_cpp_table() {
        // Spot checks against include/basalt/artifact/gguf_reader.hpp.
        assert_eq!(block_geometry(0), Some((1, 4)));
        assert_eq!(block_geometry(1), Some((1, 2)));
        assert_eq!(block_geometry(30), Some((1, 2)));
        assert_eq!(block_geometry(8), Some((32, 34)));
        assert_eq!(block_geometry(15), Some((256, 292)));
        assert_eq!(block_geometry(39), Some((32, 17)));
        assert_eq!(block_geometry(40), Some((64, 36)));
        assert_eq!(block_geometry(45), Some((64, 36)));
        assert_eq!(block_geometry(46), Some((128, 132)));
        assert_eq!(block_geometry(181), Some((160, 22)));
        assert_eq!(block_geometry(188), Some((160, 162)));
        assert_eq!(block_geometry(999), None);
    }

    #[test]
    fn byte_len_follows_the_block_geometry() {
        // The Qwen4 pack's embedding: Q8_0 [2048, 248320] = 508_559_360 values.
        let t = TensorInfo {
            name: "token_embd.weight".into(),
            shape: vec![2048, 248320],
            type_id: 8,
            offset: 0,
        };
        assert_eq!(t.elements(), 508_559_360);
        assert_eq!(t.byte_len(), Some(508_559_360 / 32 * 34));
    }

    #[test]
    fn byte_len_refuses_a_ragged_dimension() {
        let t = TensorInfo { name: "x".into(), shape: vec![33], type_id: 8, offset: 0 };
        assert_eq!(t.byte_len(), None);
    }

    #[test]
    fn meta_value_reads_back_across_types() {
        assert_eq!(MetaValue::U32(7).as_u64(), Some(7));
        assert_eq!(MetaValue::I32(-7).as_i64(), Some(-7));
        assert_eq!(MetaValue::Bool(true).as_bool(), Some(true));
        assert_eq!(MetaValue::F32(1.5).as_f64(), Some(1.5));
        assert_eq!(MetaValue::String("qwen4exp".into()).as_str(), Some("qwen4exp"));
    }
}
