//! The dense-index view of a pack's weights: what the layout checks and the future loader need to
//! know about a tensor before any byte is read.
//!
//! This is the metadata half of `WeightTable::load` (`src/core/weights.cpp`) without the arena and
//! the device copy. A row with `code_bits != 0` and `dst_bytes == 0` carries only the shape of a
//! tensor whose values another form serves (`meta.dense_i8`, a native GGUF projection, `head_i8` or
//! the embedding); the C++ loader skips those rows through the `skip` set and keeps their metadata
//! with no arena bytes. Until the skip-set resolver exists this table marks them `shape_only` and
//! still validates their dimensions.

use basalt_container::{DenseIndex, HcFp8Table, IndexRow, WeightKind};
use std::collections::BTreeMap;

/// One tensor's metadata, the fields `WeightRef` exposes to the shape checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightMeta {
    pub name: String,
    /// The manifest's own shape; `ne0` is the contiguous axis.
    pub ne0: i64,
    pub ne1: i64,
    pub elements: i64,
    pub kind: WeightKind,
    /// Engine-form byte count (`dst_bytes` in the index).
    pub bytes: u64,
    pub code_bits: i32,
    pub code_bias: i32,
    pub group_elems: i32,
    pub codebook_iq4nl: bool,
    pub has_offset: bool,
    pub codes_bytes: u64,
    pub scales_bytes: u64,
    pub offset_bytes: u64,
    pub scales_fp16: bool,
    pub act_kind: i32,
    /// The index spelled the 16-bit float as index kind 4 or 5.
    pub raw16: bool,
    /// The index's file id (0 is the dense pool).
    pub file: i32,
    pub src_off: u64,
    pub src_bytes: u64,
    pub dst_off: u64,
    pub dst_bytes: u64,
    /// True for a row with no engine-form bytes (served from a copy or source tensor).
    pub shape_only: bool,
}

impl WeightMeta {
    pub fn quantized(&self) -> bool {
        self.code_bits != 0
    }
}

/// The pack's dense-index rows, keyed by tensor name.
#[derive(Debug, Clone, Default)]
pub struct WeightTable {
    rows: BTreeMap<String, WeightMeta>,
}

impl WeightTable {
    /// Builds the metadata table from a parsed `dense.index`, applying the same row checks
    /// `WeightTable::load` applies before it copies any bytes.
    pub fn from_dense_index(idx: &DenseIndex) -> Result<Self, String> {
        let mut rows = BTreeMap::new();
        for r in &idx.rows {
            let wm = weight_meta_of(r)?;
            rows.insert(wm.name.clone(), wm);
        }
        Ok(Self { rows })
    }

    /// Adds the pack's `hc_fp8` rows the way `hc_fp8_place` + `WeightTable::add_fp8` do: every
    /// non-draft entry becomes a row with `ne0 = cols`, `ne1 = rows`, Verbatim kind and its code
    /// byte count. A name already in the table is refused (`add_fp8` refuses a duplicate row).
    pub fn add_hc_fp8(&mut self, table: &HcFp8Table) -> Result<(), String> {
        for e in &table.entries {
            if e.name.starts_with("mtp.") {
                continue;
            }
            if self.rows.contains_key(&e.name) {
                return Err(format!("hc_fp8: {} is in the dense pool too", e.name));
            }
            let ne0 = e.cols as i64;
            let ne1 = e.rows as i64;
            self.rows.insert(
                e.name.clone(),
                WeightMeta {
                    name: e.name.clone(),
                    ne0,
                    ne1,
                    elements: ne0 * ne1,
                    kind: WeightKind::Verbatim,
                    bytes: ne0 as u64 * ne1 as u64,
                    code_bits: 0,
                    code_bias: 0,
                    group_elems: 0,
                    codebook_iq4nl: false,
                    has_offset: false,
                    codes_bytes: 0,
                    scales_bytes: 0,
                    offset_bytes: 0,
                    scales_fp16: false,
                    act_kind: 0,
                    raw16: false,
                    file: 0,
                    src_off: 0,
                    src_bytes: 0,
                    dst_off: 0,
                    dst_bytes: 0,
                    shape_only: true,
                },
            );
        }
        Ok(())
    }

    pub fn find(&self, name: &str) -> Option<&WeightMeta> {
        self.rows.get(name)
    }

    pub fn all(&self) -> &BTreeMap<String, WeightMeta> {
        &self.rows
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Validates and converts one dense-index row into [`WeightMeta`].
fn weight_meta_of(r: &IndexRow) -> Result<WeightMeta, String> {
    if r.ne0 < 0 || r.ne1 < 0 {
        return Err(format!("{}: invalid tensor dimensions in dense index", r.name));
    }
    let ne1_eff = if r.ne1 > 0 { r.ne1 } else { 1 };
    let elements = (r.ne0 as u64)
        .checked_mul(ne1_eff as u64)
        .ok_or_else(|| format!("{}: invalid tensor dimensions in dense index", r.name))?;
    if elements > i64::MAX as u64 {
        return Err(format!("{}: invalid tensor dimensions in dense index", r.name));
    }
    let elements = elements as i64;

    let shape_only = r.code_bits != 0 && r.dst_bytes == 0;

    if !shape_only {
        if r.codes_bytes != 0 {
            // A quantized tensor: codes, then scales, then the optional offset plane, each
            // contiguous in the source span in that order.
            let src_scale_bytes = if r.scales_fp16 != 0 { r.scales_bytes / 2 } else { r.scales_bytes };
            if r.scales_bytes != 0
                && r.scales_fp16 != 0
                && (r.scales_bytes % 2 != 0 || src_scale_bytes * 2 != r.scales_bytes)
            {
                return Err(format!("{}: an fp16 scale plane of an odd byte count", r.name));
            }
            let sum_src = r
                .codes_bytes
                .checked_add(src_scale_bytes)
                .and_then(|s| s.checked_add(r.offset_bytes))
                .ok_or_else(|| format!("{}: segment byte sum overflows", r.name))?;
            let sum_dst = r
                .codes_bytes
                .checked_add(r.scales_bytes)
                .and_then(|s| s.checked_add(r.offset_bytes))
                .ok_or_else(|| format!("{}: segment byte sum overflows", r.name))?;
            if sum_src != r.src_bytes || sum_dst != r.dst_bytes {
                return Err(format!(
                    "{}: the segments cover {}/{} B but the index says {}/{} - the plane layout this loader built is not the one the index describes",
                    r.name, sum_src, sum_dst, r.src_bytes, r.dst_bytes
                ));
            }
        } else {
            // Everything else is one run whose transform is the row's kind. The two promoted types
            // shrink 4 B/elem to 2; the rest are already the engine form.
            let promoted = !r.raw16 && matches!(r.kind, WeightKind::Bf16InF32 | WeightKind::F16InF32);
            if promoted {
                let want_src = (elements as u64).saturating_mul(4);
                let want_dst = elements.saturating_mul(2) as u64;
                if r.src_bytes != want_src || r.dst_bytes != want_dst {
                    return Err(format!(
                        "{}: a promoted tensor of {} elements is {} B in and {} B out, not {}/{}",
                        r.name, elements, r.src_bytes, r.dst_bytes, want_src, want_dst
                    ));
                }
            }
        }
    }

    Ok(WeightMeta {
        name: r.name.clone(),
        ne0: r.ne0,
        ne1: r.ne1,
        elements,
        kind: r.kind,
        bytes: r.dst_bytes,
        code_bits: r.code_bits,
        code_bias: r.code_bias,
        group_elems: r.group_elems,
        codebook_iq4nl: r.codebook != 0,
        has_offset: r.has_offset != 0,
        codes_bytes: r.codes_bytes,
        scales_bytes: r.scales_bytes,
        offset_bytes: r.offset_bytes,
        scales_fp16: r.scales_fp16 != 0,
        act_kind: r.act_kind,
        raw16: r.raw16,
        file: r.file,
        src_off: r.src_off,
        src_bytes: r.src_bytes,
        dst_off: r.dst_off,
        dst_bytes: r.dst_bytes,
        shape_only,
    })
}

/// A layer's tensors resolved by name: `get("attn_qkv.weight")` looks up
/// `blk.<layer>.attn_qkv.weight`.
pub struct LayerView<'a> {
    table: &'a WeightTable,
    layer: i64,
}

impl<'a> LayerView<'a> {
    pub fn new(table: &'a WeightTable, layer: i64) -> Self {
        Self { table, layer }
    }

    pub fn layer(&self) -> i64 {
        self.layer
    }

    pub fn name(&self, suffix: &str) -> String {
        format!("blk.{}.{}", self.layer, suffix)
    }

    pub fn get(&self, suffix: &str) -> Option<&'a WeightMeta> {
        self.table.find(&self.name(suffix))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> DenseIndex {
        DenseIndex::parse(text, "test").unwrap()
    }

    #[test]
    fn one_dimensional_rows_count_elements_as_ne0() {
        let idx = parse(
            "# dense index v3\n# align 64 pool 64 tensors 1\n\
             blk.0.ssm_a 0 2 0 128 0 128 32 0 0 0 1 0 0 0 0 0 0 0\n",
        );
        let t = WeightTable::from_dense_index(&idx).unwrap();
        let w = t.find("blk.0.ssm_a").unwrap();
        assert_eq!(w.elements, 32);
        assert_eq!(w.kind, WeightKind::F32);
        assert_eq!(w.bytes, 128);
        assert!(!w.shape_only);
    }

    #[test]
    fn a_shape_only_quantized_row_is_kept_as_metadata() {
        let idx = parse(
            "# dense index v3\n# align 64 pool 64 tensors 1\n\
             blk.0.attn_qkv.weight 0 0 0 0 0 0 2048 8192 8 0 32 0 0 0 0 0 0 0\n",
        );
        let t = WeightTable::from_dense_index(&idx).unwrap();
        let w = t.find("blk.0.attn_qkv.weight").unwrap();
        assert!(w.shape_only);
        assert_eq!(w.ne0, 2048);
        assert_eq!(w.ne1, 8192);
        assert_eq!(w.elements, 2048 * 8192);
        assert_eq!(w.kind, WeightKind::Verbatim);
    }

    #[test]
    fn a_promoted_row_must_carry_both_byte_counts() {
        // kind 4 is normalised to Bf16InF32 with raw16 set, so its bytes are the 2 B/elem copy.
        let ok = parse(
            "# dense index v3\n# align 64 pool 64 tensors 1\n\
             blk.0.w 0 4 0 8 0 8 2 0 0 0 1 0 0 0 0 0 0 0\n",
        );
        let t = WeightTable::from_dense_index(&ok).unwrap();
        assert_eq!(t.find("blk.0.w").unwrap().bytes, 8);

        // kind 1 is the 4 B/elem promoted form with no raw16 flag.
        let bad = parse(
            "# dense index v3\n# align 64 pool 64 tensors 1\n\
             blk.0.w 0 1 0 8 0 8 2 0 0 0 1 0 0 0 0 0 0 0\n",
        );
        let err = WeightTable::from_dense_index(&bad).unwrap_err();
        assert!(err.contains("a promoted tensor of 2 elements is 8 B in and 8 B out, not 8/4"), "{err}");
    }

    #[test]
    fn a_quantized_plane_must_sum_to_the_index_byte_counts() {
        let bad = parse(
            "# dense index v3\n# align 64 pool 64 tensors 1\n\
             blk.0.w 0 0 0 100 0 100 32 1 8 0 32 0 0 64 34 0 0 0\n",
        );
        let err = WeightTable::from_dense_index(&bad).unwrap_err();
        assert!(err.contains("the segments cover 98/98 B but the index says 100/100"), "{err}");
    }
}
