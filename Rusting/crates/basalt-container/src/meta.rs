//! The `meta` section: the pack's JSON metadata, turned into the same [`GgufMeta`] a real GGUF
//! would produce.
//!
//! `meta.gguf_kv` holds the source GGUF's metadata and `meta.tensors` holds every source tensor's
//! type, shape and offset. The offsets are relative to a section (the `gguf` section unless the
//! tensor names another, such as the Engram table), and this module resolves them to absolute file
//! offsets — so a loader that reads GGUF tensors in place reads them from the `.basalt` unchanged.
//!
//! This is the Rust side of `ModelFile::register_gguf_view`.

use crate::format::{ContainerError, FileRange, Result};
use crate::gguf::{GgufMeta, MetaValue, TensorInfo};
use crate::model_file::ModelFile;
use serde_json::Value;

/// The container's parsed metadata.
#[derive(Debug, Clone)]
pub struct PackMeta {
    /// The raw `meta` JSON, for fields no typed accessor covers yet.
    pub json: Value,
    /// `gguf_kv` plus `tensors`, with absolute offsets.
    pub gguf: GgufMeta,
}

impl PackMeta {
    /// Parses the container's `meta` section and resolves every tensor offset.
    pub fn load(mf: &ModelFile) -> Result<Self> {
        let path = mf.path().display().to_string();
        let raw = mf.section_bytes("meta")?;
        let json: Value = serde_json::from_slice(raw).map_err(|e| ContainerError::Meta {
            path: path.clone(),
            detail: e.to_string(),
        })?;
        if !json.is_object() {
            return Err(ContainerError::Meta { path, detail: "meta is not a JSON object".into() });
        }
        let gguf = resolve_gguf_view(mf, &json)?;
        Ok(Self { json, gguf })
    }

    pub fn name(&self) -> Option<&str> {
        self.json.get("name").and_then(Value::as_str)
    }

    pub fn format(&self) -> Option<&str> {
        self.json.get("format").and_then(Value::as_str)
    }

    pub fn version(&self) -> Option<u64> {
        self.json.get("version").and_then(Value::as_u64)
    }

    pub fn license(&self) -> Option<&str> {
        self.json.get("license").and_then(Value::as_str)
    }

    /// The architecture the source GGUF named, e.g. `qwen4exp`.
    pub fn arch(&self) -> Option<&str> {
        self.gguf.architecture()
    }

    /// A `gguf_kv` entry.
    pub fn kv(&self, key: &str) -> Option<&MetaValue> {
        self.gguf.get(key)
    }

    /// A `gguf_kv` entry as an integer.
    pub fn kv_i64(&self, key: &str) -> Option<i64> {
        self.gguf.get(key).and_then(MetaValue::as_i64)
    }

    /// A `gguf_kv` entry as a float.
    pub fn kv_f64(&self, key: &str) -> Option<f64> {
        self.gguf.get(key).and_then(MetaValue::as_f64)
    }

    /// A `gguf_kv` entry as a string.
    pub fn kv_str(&self, key: &str) -> Option<&str> {
        self.gguf.get(key).and_then(MetaValue::as_str)
    }

    /// A `gguf_kv` entry as a bool.
    pub fn kv_bool(&self, key: &str) -> Option<bool> {
        self.gguf.get(key).and_then(MetaValue::as_bool)
    }

    /// A `gguf_kv` entry as an array of integers, the shape every per-layer list uses.
    pub fn kv_i64_array(&self, key: &str) -> Option<Vec<i64>> {
        self.gguf.get(key)?.as_array().map(|a| a.iter().filter_map(MetaValue::as_i64).collect())
    }

    /// Reads `meta.hc_fp8` into the FP8 hyper-connection table, the way `hc_fp8_read` does.
    ///
    /// A pack without `meta.hc_fp8` returns an empty table. When the record is present the
    /// `hc_fp8` section must exist, and every entry's codes and scales must lie inside it.
    pub fn hc_fp8(&self, mf: &ModelFile) -> Result<HcFp8Table> {
        let path = mf.path().display().to_string();
        let wrap = |detail: String| ContainerError::Meta { path: path.clone(), detail };
        let Some(rec) = self.json.get("hc_fp8") else {
            return Ok(HcFp8Table::default());
        };
        let Some(section) = mf.find("hc_fp8").filter(|s| s.bytes != 0) else {
            return Err(wrap("meta.hc_fp8 does not describe the hc_fp8 section".into()));
        };
        let Some(tensors) = rec.get("tensors").and_then(Value::as_object) else {
            return Err(wrap("meta.hc_fp8 does not describe the hc_fp8 section".into()));
        };
        let section_path = mf.section_path(section).to_path_buf();
        let mut entries = Vec::with_capacity(tensors.len());
        for (name, e) in tensors {
            let bad = || wrap(format!("meta.hc_fp8: {name} lies outside the section"));
            let field = |k: &str| e.get(k).and_then(Value::as_u64);
            let (Some(rows), Some(cols), Some(codes), Some(scales)) =
                (field("rows"), field("cols"), field("codes"), field("scales"))
            else {
                return Err(bad());
            };
            if rows > u32::MAX as u64 || cols > u32::MAX as u64 {
                return Err(bad());
            }
            let Some(q_bytes) = rows.checked_mul(cols) else { return Err(bad()) };
            let Some(s_bytes) = rows.checked_mul(2) else { return Err(bad()) };
            if codes > section.bytes
                || q_bytes > section.bytes - codes
                || scales > section.bytes
                || s_bytes > section.bytes - scales
            {
                return Err(bad());
            }
            entries.push(HcFp8Entry {
                name: name.clone(),
                path: section_path.clone(),
                rows: rows as u32,
                cols: cols as u32,
                codes: section.offset + codes,
                scales: section.offset + scales,
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(HcFp8Table { entries })
    }
}

// ================================ the hc_fp8 table ================================

/// One matrix of the `hc_fp8` section: E4M3 codes `[rows][cols]` at `codes`, BF16 row scales
/// `[rows]` at `scales`. Both offsets are absolute offsets in the part file `path`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HcFp8Entry {
    pub name: String,
    pub path: std::path::PathBuf,
    pub rows: u32,
    pub cols: u32,
    pub codes: u64,
    pub scales: u64,
}

impl HcFp8Entry {
    /// The E4M3 code bytes.
    pub fn code_bytes(&self) -> u64 {
        self.rows as u64 * self.cols as u64
    }

    /// The BF16 scale plane's bytes.
    pub fn scale_bytes(&self) -> u64 {
        self.rows as u64 * 2
    }

    /// The code and scale byte ranges, matching `FileRange`s.
    pub fn code_range(&self) -> FileRange {
        FileRange::new(self.path.clone(), self.codes, self.code_bytes())
    }

    pub fn scale_range(&self) -> FileRange {
        FileRange::new(self.path.clone(), self.scales, self.scale_bytes())
    }
}

/// The parsed `meta.hc_fp8` table.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HcFp8Table {
    pub entries: Vec<HcFp8Entry>,
}

impl HcFp8Table {
    pub fn find(&self, name: &str) -> Option<&HcFp8Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The copy of `name` when its shape is `rows x cols`, else `None`.
    pub fn find_shaped(&self, name: &str, rows: u32, cols: u32) -> Option<&HcFp8Entry> {
        self.find(name).filter(|e| e.rows == rows && e.cols == cols)
    }

    pub fn is_loaded(&self) -> bool {
        !self.entries.is_empty()
    }
}

/// Converts a JSON value to a [`MetaValue`], the way `meta_value` does in `src/core/model_file.cpp`.
fn meta_value(j: &Value) -> MetaValue {
    match j {
        Value::Bool(b) => MetaValue::Bool(*b),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                MetaValue::U64(u)
            } else if let Some(i) = n.as_i64() {
                MetaValue::I64(i)
            } else {
                MetaValue::F64(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => MetaValue::String(s.clone()),
        Value::Array(a) => MetaValue::Array(a.iter().map(meta_value).collect()),
        // A nested object has no GGUF spelling; the C++ reader maps it to U32(0), and so does this.
        Value::Object(_) | Value::Null => MetaValue::U32(0),
    }
}

/// Builds the GGUF view: `gguf_kv` as metadata, `tensors` as a directory with absolute offsets.
fn resolve_gguf_view(mf: &ModelFile, meta: &Value) -> Result<GgufMeta> {
    let path = mf.path().display().to_string();
    let wrap = |detail: String| ContainerError::Meta { path: path.clone(), detail };

    let kv_json = meta.get("gguf_kv").and_then(Value::as_object);
    let tensors_json = meta.get("tensors").and_then(Value::as_object);
    let (Some(kv_json), Some(tensors_json)) = (kv_json, tensors_json) else {
        return Err(wrap("meta has no gguf_kv / tensors".into()));
    };

    let mut kv = std::collections::BTreeMap::new();
    for (k, v) in kv_json {
        kv.insert(k.clone(), meta_value(v));
    }

    let mut tensors = Vec::with_capacity(tensors_json.len());
    for (name, t) in tensors_json {
        let obj = t.as_object().ok_or_else(|| wrap(format!("meta.tensors['{name}'] is not an object")))?;

        let type_id = obj.get("type_id").and_then(Value::as_u64).ok_or_else(|| {
            wrap(format!("meta.tensors['{name}'] has no non-negative integer type_id"))
        })?;
        if type_id > u32::MAX as u64 {
            return Err(wrap(format!("meta.tensors['{name}'] type_id {type_id} is out of range")));
        }
        let shape_json = obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| wrap(format!("meta.tensors['{name}'] has no shape array")))?;
        if shape_json.is_empty() || shape_json.len() > 4 {
            return Err(wrap(format!(
                "meta.tensors['{name}'] has {} dimensions, this reader reads 1 to 4",
                shape_json.len()
            )));
        }
        let mut shape = Vec::with_capacity(shape_json.len());
        for d in shape_json {
            let v = d.as_u64().ok_or_else(|| {
                wrap(format!("meta.tensors['{name}'] has a non-integer or negative dimension"))
            })?;
            shape.push(v);
        }
        let off = obj.get("offset").and_then(Value::as_u64).ok_or_else(|| {
            wrap(format!("meta.tensors['{name}'] has no non-negative integer offset"))
        })?;

        // A tensor may name another section (the Engram table); its offset is relative to that one.
        let section_name = obj.get("section").and_then(Value::as_str).unwrap_or("gguf");
        let section = mf.find(section_name).ok_or_else(|| {
            wrap(format!("tensor {name} names a missing section {section_name}"))
        })?;

        if off > section.bytes {
            return Err(wrap(format!("tensor {name} runs past the end of its section")));
        }
        if let Some(bytes) = obj.get("bytes") {
            let n = bytes.as_u64().ok_or_else(|| {
                wrap(format!("meta.tensors['{name}'] has a non-integer byte count"))
            })?;
            if n > section.bytes - off {
                return Err(wrap(format!("tensor {name} runs past the end of its section")));
            }
        }

        tensors.push(TensorInfo {
            name: name.clone(),
            shape,
            type_id: type_id as u32,
            offset: section.offset + off,
        });
    }

    Ok(GgufMeta { kv, tensors })
}

// ================================ the hc8 table ================================

const HC8_MAGIC: [u8; 8] = *b"BASALTH8";
const HC8_VERSION: u32 = 1;
/// The header is `magic[8]`, `version`, `n_entries`.
const HC8_HEADER_BYTES: usize = 16;
/// One entry is `name[128]`, four `u32` and two `u64`.
const HC8_ENTRY_BYTES: usize = 160;
/// The C++ reader refuses an entry count past this as implausible.
const HC8_MAX_ENTRIES: u32 = 4096;

/// One 8-bit hyper-connection matrix in the `hc8` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hc8Entry {
    /// The weight table's tensor name, e.g. `blk.0.hc_attn_down.weight`.
    pub name: String,
    pub rows: u32,
    pub cols: u32,
    /// Scales per row. A row's `cols / 32` scales come first and the rest are zero.
    pub srow: u32,
    /// From the start of the section, a multiple of 256.
    pub offset: u64,
    /// `rows * cols` int8 codes plus `rows * srow` f16 scales.
    pub bytes: u64,
}

impl Hc8Entry {
    /// The int8 codes' bytes.
    pub fn code_bytes(&self) -> u64 {
        self.rows as u64 * self.cols as u64
    }

    /// The f16 scale plane's bytes.
    pub fn scale_bytes(&self) -> u64 {
        self.rows as u64 * self.srow as u64 * 2
    }
}

/// The `hc8` section: the int8 copies of the hyper-connection matrices.
///
/// Layout (little-endian): `Hc8Header`, then `n_entries` `Hc8Entry` records, then the data at each
/// entry's offset — `rows x cols` int8 codes followed by `rows x srow` f16 scales.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Hc8Table {
    pub entries: Vec<Hc8Entry>,
}

impl Hc8Table {
    /// Parses the `hc8` section, or returns an empty table when the pack has none.
    ///
    /// Every entry is checked the way `hc8_read` checks it: the declared byte count must be exactly
    /// the codes plus the scales, the offset must be 256-aligned and inside the section, `cols` must
    /// be a multiple of 32 and `srow` must cover at least the `cols / 32` scales a row uses. An entry
    /// that lies about its size would otherwise be read as another entry's data.
    pub fn load(mf: &ModelFile) -> Result<Self> {
        let Some(raw) = mf.bytes("hc8") else {
            return Ok(Self::default());
        };
        let path = mf.path().display().to_string();
        let wrap = |detail: String| ContainerError::Meta { path: path.clone(), detail };

        if raw.len() < HC8_HEADER_BYTES {
            return Err(wrap("hc8: the section is too short for a header".into()));
        }
        if raw[..8] != HC8_MAGIC {
            return Err(wrap("hc8: bad magic".into()));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != HC8_VERSION {
            return Err(wrap(format!("hc8: version {version}, this reader reads version {HC8_VERSION}")));
        }
        let n = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        if n > HC8_MAX_ENTRIES {
            return Err(wrap(format!("hc8: implausible entry count {n}")));
        }
        let n = n as usize;

        let need = HC8_HEADER_BYTES + n * HC8_ENTRY_BYTES;
        if raw.len() < need {
            return Err(wrap(format!("hc8: {n} entries need {need} bytes, the section holds {}", raw.len())));
        }

        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let at = HC8_HEADER_BYTES + i * HC8_ENTRY_BYTES;
            let e = &raw[at..at + HC8_ENTRY_BYTES];
            let end = e[..128].iter().position(|&b| b == 0).unwrap_or(128);
            let name = String::from_utf8_lossy(&e[..end]).into_owned();
            let u32_at = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap());
            let u64_at = |o: usize| u64::from_le_bytes(e[o..o + 8].try_into().unwrap());
            let entry = Hc8Entry {
                name,
                rows: u32_at(128),
                cols: u32_at(132),
                srow: u32_at(136),
                // the fourth u32 is reserved
                offset: u64_at(144),
                bytes: u64_at(152),
            };

            let want = entry.code_bytes() + entry.scale_bytes();
            let malformed = |why: &str| {
                wrap(format!("hc8: entry '{}' is malformed: {why}", entry.name))
            };
            if entry.bytes != want {
                return Err(malformed(&format!("it declares {} bytes, its shape needs {want}", entry.bytes)));
            }
            if entry.offset % 256 != 0 {
                return Err(malformed("its offset is not a multiple of 256"));
            }
            if entry.offset > raw.len() as u64 || want > raw.len() as u64 - entry.offset {
                return Err(malformed("it lies outside the section"));
            }
            if entry.cols % 32 != 0 {
                return Err(malformed("its column count is not a multiple of 32"));
            }
            if entry.srow < entry.cols / 32 {
                return Err(malformed("it holds fewer scales than a row needs"));
            }
            entries.push(entry);
        }
        Ok(Self { entries })
    }

    pub fn find(&self, name: &str) -> Option<&Hc8Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The `mtp.`-prefixed names are the draft layer's own matrices.
    pub fn mtp_entries(&self) -> impl Iterator<Item = &Hc8Entry> {
        self.entries.iter().filter(|e| e.name.starts_with("mtp."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_value_follows_the_cpp_mapping() {
        assert_eq!(meta_value(&serde_json::json!(true)), MetaValue::Bool(true));
        assert_eq!(meta_value(&serde_json::json!(7)), MetaValue::U64(7));
        assert_eq!(meta_value(&serde_json::json!(-7)), MetaValue::I64(-7));
        assert_eq!(meta_value(&serde_json::json!(1.5)), MetaValue::F64(1.5));
        assert_eq!(meta_value(&serde_json::json!("x")), MetaValue::String("x".into()));
        // a nested object has no GGUF spelling
        assert_eq!(meta_value(&serde_json::json!({"a": 1})), MetaValue::U32(0));
        assert_eq!(meta_value(&serde_json::json!(null)), MetaValue::U32(0));
        assert_eq!(
            meta_value(&serde_json::json!([1, 2])),
            MetaValue::Array(vec![MetaValue::U64(1), MetaValue::U64(2)])
        );
    }
}
