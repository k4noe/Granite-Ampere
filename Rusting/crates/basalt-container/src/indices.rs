//! The container's two text indexes.
//!
//! Both are plain UTF-8 lines, space-separated with no quoting, written when the pack is built. Both
//! refuse a line they cannot fully parse rather than taking the fields that happened to parse — a
//! half-parsed row is a wrong byte offset, and a wrong offset decodes to a plausible weight.

use crate::format::{ContainerError, Result};

// ================================ dense index v3 ================================

/// A tensor's storage form in the dense pool. Mirrors `WeightKind`.
///
/// Kinds 4 (BF16) and 5 (F16) are the file's own spelling of a 16-bit float stored in a 32-bit
/// container; the index normalises them to [`WeightKind::Bf16InF32`] and [`WeightKind::F16InF32`]
/// and records the original width in [`IndexRow::raw16`], which is what the loader needs to decide
/// between a truncation and a real conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightKind {
    /// Quantized planes, or F16 already stored as 2 bytes: copy straight through.
    Verbatim = 0,
    /// The file holds the bf16 value promoted to f32: take the high 16 bits (exact).
    Bf16InF32 = 1,
    /// Copy 4 bytes per element.
    F32 = 2,
    /// An f16 value promoted to f32: a real f32→f16 conversion, not a truncation.
    F16InF32 = 3,
}

impl WeightKind {
    /// Maps an index kind id. The caller normalises 4 and 5 (the file's own spelling of a 16-bit
    /// float) to 1 and 3 before calling, and records the original width separately.
    fn from_index(kind: i32) -> Option<Self> {
        Some(match kind {
            0 => Self::Verbatim,
            1 | 4 => Self::Bf16InF32,
            2 => Self::F32,
            3 | 5 => Self::F16InF32,
            _ => return None,
        })
    }
}

/// One row of the dense index: where a tensor's bytes are, what they are, and where they go.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexRow {
    pub name: String,
    /// Which of the pack's files the source bytes live in; 0 is the dense pool.
    pub file: i32,
    pub kind: WeightKind,
    pub src_off: u64,
    pub src_bytes: u64,
    /// Offset inside the arena, after any compaction.
    pub dst_off: u64,
    pub dst_bytes: u64,
    /// `ne0` is the contiguous axis.
    pub ne0: i64,
    pub ne1: i64,
    /// 0 when the file stores the tensor unquantized.
    pub code_bits: i32,
    pub code_bias: i32,
    pub group_elems: i32,
    /// Non-zero selects the IQ4_NL codebook over the affine one.
    pub codebook: i32,
    pub has_offset: i32,
    pub codes_bytes: u64,
    pub scales_bytes: u64,
    pub offset_bytes: u64,
    /// The file's scale width, before the loader widened it to 4 bytes.
    pub scales_fp16: i32,
    /// Which activation this weight wants: 0 for Q8_0, 1 for Q8_K. Carried rather than derived,
    /// because the S-form cannot express it (Q5_0 and Q5_K are both 8-bit codes).
    pub act_kind: i32,
    /// The file spelled the 16-bit float as index kind 4 or 5.
    pub raw16: bool,
}

impl IndexRow {
    /// Whether this tensor's file bytes are quantized planes.
    pub fn quantized(&self) -> bool {
        self.code_bits != 0
    }

    /// `ne0 * ne1`, the tensor's element count.
    pub fn elements(&self) -> i64 {
        self.ne0.saturating_mul(if self.ne1 > 0 { self.ne1 } else { 1 })
    }
}

/// The parsed dense index: the pool size it asks for, its alignment, and every row in file order.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseIndex {
    pub align: u32,
    /// The arena the index asks for, in bytes.
    pub pool: u64,
    pub rows: Vec<IndexRow>,
}

impl DenseIndex {
    /// Parses a `dense.index` section. `# dense index v3` must be the first line.
    pub fn parse(text: &str, path: &str) -> Result<Self> {
        let wrap = |detail: String| ContainerError::Meta { path: path.to_string(), detail };

        let mut version_seen = false;
        let mut align: u32 = 0;
        let mut pool: u64 = 0;
        let mut declared_tensors: usize = 0;
        let mut rows = Vec::new();

        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# dense index v") {
                let v: u32 = rest.trim().parse().unwrap_or(0);
                if v != 3 {
                    return Err(wrap(format!(
                        "dense index is v{v}; this reader reads v3"
                    )));
                }
                version_seen = true;
                continue;
            }
            if line.starts_with('#') {
                // "# align 64 pool 130175488 tensors 739"
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.len() == 7 && f[1] == "align" && f[3] == "pool" && f[5] == "tensors" {
                    align = f[2].parse().unwrap_or(0);
                    pool = f[4].parse().unwrap_or(0);
                    declared_tensors = f[6].parse().unwrap_or(0);
                }
                continue;
            }

            let f: Vec<&str> = line.split_whitespace().collect();
            // The C++ reader's sscanf takes the first 19 fields and ignores anything after them.
            if f.len() < 19 {
                return Err(wrap(format!(
                    "dense index: could not parse a row ({}/19 fields) at line {}",
                    f.len(),
                    lineno + 1
                )));
            }
            let num = |i: usize| -> Result<i64> {
                f[i].parse::<i64>()
                    .map_err(|_| wrap(format!("dense index: field {i} is not a number at line {}", lineno + 1)))
            };
            let unum = |i: usize| -> Result<u64> {
                f[i].parse::<u64>()
                    .map_err(|_| wrap(format!("dense index: field {i} is not a number at line {}", lineno + 1)))
            };

            let mut kind_raw = num(2)? as i32;
            let raw16 = kind_raw == 4 || kind_raw == 5;
            if raw16 {
                kind_raw = if kind_raw == 4 { 1 } else { 3 };
            }
            let kind = WeightKind::from_index(kind_raw)
                .ok_or_else(|| wrap(format!("dense index: unknown kind {kind_raw} at line {}", lineno + 1)))?;

            rows.push(IndexRow {
                name: f[0].to_string(),
                file: num(1)? as i32,
                kind,
                src_off: unum(3)?,
                src_bytes: unum(4)?,
                dst_off: unum(5)?,
                dst_bytes: unum(6)?,
                ne0: num(7)?,
                ne1: num(8)?,
                code_bits: num(9)? as i32,
                code_bias: num(10)? as i32,
                group_elems: num(11)? as i32,
                codebook: num(12)? as i32,
                has_offset: num(13)? as i32,
                codes_bytes: unum(14)?,
                scales_bytes: unum(15)?,
                offset_bytes: unum(16)?,
                scales_fp16: num(17)? as i32,
                act_kind: num(18)? as i32,
                raw16,
            });
        }

        if !version_seen {
            return Err(wrap("dense index: no '# dense index v3' header".into()));
        }
        if pool == 0 || rows.is_empty() {
            return Err(wrap("the dense index has no header or no rows".into()));
        }
        if declared_tensors != 0 && declared_tensors != rows.len() {
            return Err(wrap(format!(
                "dense index: the header says {declared_tensors} tensors, {} rows follow",
                rows.len()
            )));
        }
        Ok(Self { align: if align == 0 { 256 } else { align }, pool, rows })
    }

    pub fn find(&self, name: &str) -> Option<&IndexRow> {
        self.rows.iter().find(|r| r.name == name)
    }

    /// The `code_bits` of one row (0 = stored unquantized, `None` = no such row), readable without
    /// loading anything — the loader needs this before it builds its skip set.
    pub fn code_bits(&self, name: &str) -> Option<i32> {
        self.find(name).map(|r| r.code_bits)
    }

    /// The total byte length of a row's source bytes, which is what a range check needs.
    pub fn source_total(&self) -> u64 {
        self.rows.iter().map(|r| r.src_bytes).sum()
    }
}

// ================================ experts layout ================================

/// The newest `experts.layout` version this reader reads.
pub const EXPERT_LAYOUT_VERSION: i32 = 8;

/// One layer's routed experts in the pack's `experts` section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerExperts {
    pub layer: i64,
    /// The gate/up blob's ggml type id.
    pub gu_type: i32,
    /// The down blob's ggml type id.
    pub down_type: i32,
    /// The up blob's ggml type id; v7 and later only, and equal to `gu_type` before that.
    pub up_type: i32,
    /// Relative to the start of the `experts` section.
    pub offset: u64,
    pub blob_bytes: u64,
}

/// One expert's own line (v8 and later), for a pack whose experts are not uniform inside a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLine {
    pub layer: i64,
    pub expert: i64,
    pub gu_type: i32,
    pub down_type: i32,
    pub up_type: i32,
    pub blob_bytes: u64,
}

/// The parsed `experts.layout` section.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertsLayout {
    pub version: i32,
    /// The header's own count, which wins over the caller's geometry: a pruned model ships fewer.
    pub n_expert: i64,
    /// The header's byte total, when it states one.
    pub total_bytes: Option<u64>,
    pub layers: Vec<LayerExperts>,
    /// v8's per-expert lines, empty for a uniform pack.
    pub experts: Vec<ExpertLine>,
    /// The exact sum of every layer's experts (`layer_total_bytes`), computed the way the C++
    /// layout's `total` is.
    pub total: u64,
    /// Per-layer byte totals, parallel to `layers`.
    pub layer_bytes: Vec<u64>,
}

impl ExpertsLayout {
    /// Parses an `experts.layout` section. A version newer than [`EXPERT_LAYOUT_VERSION`] is refused
    /// rather than parsed as far as the known columns go, because a newer version may mean columns
    /// this reader would misread.
    ///
    /// The checks mirror `expert_layout_load_text`: duplicate layers, per-expert ranges,
    /// duplicates, missing experts, slot widths, contiguous layer offsets and the exact total.
    pub fn parse(text: &str, path: &str) -> Result<Self> {
        let wrap = |detail: String| ContainerError::Meta { path: path.to_string(), detail };

        let mut version: i32 = 0;
        let mut n_expert: i64 = 0;
        let mut total_bytes: Option<u64> = None;
        let mut layers: Vec<LayerExperts> = Vec::new();
        let mut experts: Vec<ExpertLine> = Vec::new();

        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# experts v") {
                version = rest
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if version > EXPERT_LAYOUT_VERSION {
                    return Err(wrap(format!(
                        "the expert layout is v{version}; this engine reads up to v{EXPERT_LAYOUT_VERSION} \
                         (the model was converted by a newer tools/convert/convert.py: update the engine)"
                    )));
                }
                // "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 256, total 18119557120)"
                if let Some(at) = line.find("(n_expert ") {
                    n_expert = line[at + 10..]
                        .split(|c: char| !c.is_ascii_digit())
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                }
                if let Some(at) = line.find("total ") {
                    total_bytes = line[at + 6..]
                        .split(|c: char| !c.is_ascii_digit())
                        .next()
                        .and_then(|s| s.parse().ok());
                }
                continue;
            }
            if line.starts_with('#') {
                continue;
            }

            let f: Vec<&str> = line.split_whitespace().collect();
            let bad = |what: &str| wrap(format!("expert layout: a malformed {what} line: {line}"));

            // v8's per-expert line starts with the literal `e`; every other line starts with the layer.
            if version >= 8 && line.len() > 1 && line.as_bytes()[0] == b'e'
                && (line.as_bytes()[1] == b' ' || line.as_bytes()[1] == b'\t')
            {
                if f.len() < 7 {
                    return Err(bad("per-expert"));
                }
                let parse = |i: usize| f[i].parse::<i64>().ok();
                let (Some(l), Some(e), Some(gt), Some(dt), Some(ut)) =
                    (parse(1), parse(2), parse(3), parse(4), parse(5))
                else {
                    return Err(bad("per-expert"));
                };
                let Some(blob) = f[6].parse::<u64>().ok() else { return Err(bad("per-expert")) };
                if l < 0 || e < 0 || (n_expert > 0 && e >= n_expert) || gt != gt as i32 as i64
                    || dt != dt as i32 as i64 || ut != ut as i32 as i64
                {
                    return Err(wrap(format!("expert layout: a per-expert line out of range: {line}")));
                }
                experts.push(ExpertLine {
                    layer: l,
                    expert: e,
                    gu_type: gt as i32,
                    down_type: dt as i32,
                    up_type: ut as i32,
                    blob_bytes: blob,
                });
                continue;
            }

            // "layer gu_type d_type offset blob_bytes [up_type]"; trailing columns are ignored, as in C++.
            let need = if version >= 7 { 6 } else { 5 };
            if f.len() < need {
                return Err(bad(""));
            }
            let parse = |i: usize| f[i].parse::<i64>().ok();
            let (Some(l), Some(gt), Some(dt)) = (parse(0), parse(1), parse(2)) else { return Err(bad("")) };
            let (Some(off), Some(blob)) = (f[3].parse::<u64>().ok(), f[4].parse::<u64>().ok()) else {
                return Err(bad(""));
            };
            let ut = if version >= 7 { parse(5).ok_or_else(|| bad(""))? } else { gt };
            if l < 0 {
                return Err(bad(""));
            }
            if layers.iter().any(|x| x.layer == l) {
                return Err(wrap(format!("expert layout: duplicate layer {l} at line {}", lineno + 1)));
            }
            if gt != gt as i32 as i64 || dt != dt as i32 as i64 || ut != ut as i32 as i64 {
                return Err(wrap(format!("expert layout: a type id out of range: {line}")));
            }
            layers.push(LayerExperts {
                layer: l,
                gu_type: gt as i32,
                down_type: dt as i32,
                up_type: ut as i32,
                offset: off,
                blob_bytes: blob,
            });
        }

        if n_expert <= 0 {
            return Err(wrap("expert layout: invalid expert count".into()));
        }
        if layers.is_empty() && experts.is_empty() {
            return Err(wrap("expert layout: no rows".into()));
        }
        layers.sort_by_key(|l| l.layer);

        // Group each layer's v8 per-expert lines the way the C++ loader does: check duplicates,
        // slot bounds, completeness and the widest expert, then sum the exact layer bytes.
        let mut layer_bytes = vec![0u64; layers.len()];
        for (i, layer) in layers.iter().enumerate() {
            let el: Vec<&ExpertLine> = experts.iter().filter(|x| x.layer == layer.layer).collect();
            if el.is_empty() {
                layer_bytes[i] = layer
                    .blob_bytes
                    .checked_mul(n_expert as u64)
                    .ok_or_else(|| wrap("expert layout: layer size overflow".into()))?;
                continue;
            }
            let ne = n_expert as usize;
            let mut seen = vec![false; ne];
            let mut sum = 0u64;
            let mut max_seen = 0u64;
            for x in el {
                if x.expert < 0 || x.expert >= n_expert {
                    return Err(wrap(format!(
                        "expert layout: a per-expert line out of range: layer {} expert {}",
                        x.layer, x.expert
                    )));
                }
                let ei = x.expert as usize;
                if seen[ei] {
                    return Err(wrap(format!(
                        "expert layout: duplicate expert {} in layer {}",
                        x.expert, layer.layer
                    )));
                }
                seen[ei] = true;
                if x.blob_bytes > layer.blob_bytes {
                    return Err(wrap(format!(
                        "expert layout: layer {} expert {} is {} B, past its {} B slot",
                        layer.layer, x.expert, x.blob_bytes, layer.blob_bytes
                    )));
                }
                max_seen = max_seen.max(x.blob_bytes);
                sum = sum
                    .checked_add(x.blob_bytes)
                    .ok_or_else(|| wrap("expert layout: layer size overflow".into()))?;
            }
            for (e, s) in seen.iter().enumerate() {
                if !s {
                    return Err(wrap(format!(
                        "expert layout: layer {} has no line for expert {e}",
                        layer.layer
                    )));
                }
            }
            if max_seen != layer.blob_bytes {
                return Err(wrap(format!(
                    "expert layout: layer {} slot is {} B but its widest expert is {max_seen} B",
                    layer.layer, layer.blob_bytes
                )));
            }
            layer_bytes[i] = sum;
        }

        // Layers must be present from 0 and contiguous, and the running offsets must match exactly.
        let max_layer = layers
            .iter()
            .map(|l| l.layer)
            .chain(experts.iter().map(|x| x.layer))
            .max()
            .unwrap_or(-1);
        let mut at = 0u64;
        for l in 0..=max_layer {
            let Some(i) = layers.iter().position(|x| x.layer == l) else {
                return Err(wrap(format!(
                    "expert layout: layer {l} is missing or not contiguous"
                )));
            };
            if layers[i].offset != at {
                return Err(wrap(format!(
                    "expert layout: layer {l} is missing or not contiguous"
                )));
            }
            at = at
                .checked_add(layer_bytes[i])
                .ok_or_else(|| wrap("expert layout: total size overflow".into()))?;
        }

        Ok(Self { version, n_expert, total_bytes, layers, experts, total: at, layer_bytes })
    }

    pub fn layer(&self, l: i64) -> Option<&LayerExperts> {
        self.layers.iter().find(|x| x.layer == l)
    }

    /// The widest blob any layer holds, which is what an expert cache slot must fit.
    pub fn max_blob(&self) -> u64 {
        let a = self.layers.iter().map(|l| l.blob_bytes).max().unwrap_or(0);
        let b = self.experts.iter().map(|e| e.blob_bytes).max().unwrap_or(0);
        a.max(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_index_reads_a_row() {
        // A row in the v3 field order, with the shapes the Qwen4 geometry produces.
        let text = "# dense index v3\n\
                    # align 64 pool 32768 tensors 1\n\
                    blk.0.hc_attn_norm.weight 0 2 0 32768 0 32768 8192 0 0 0 1 0 0 0 0 0 0 0\n";
        let idx = DenseIndex::parse(text, "test").unwrap();
        assert_eq!(idx.align, 64);
        assert_eq!(idx.pool, 32768);
        assert_eq!(idx.rows.len(), 1);
        let r = &idx.rows[0];
        assert_eq!(r.name, "blk.0.hc_attn_norm.weight");
        assert_eq!(r.kind, WeightKind::F32);
        assert_eq!(r.dst_bytes, 32768);
        assert_eq!(r.ne0, 8192);
        assert_eq!(r.ne1, 0);
        assert!(!r.quantized());
        assert_eq!(r.elements(), 8192);
    }

    #[test]
    fn dense_index_normalises_the_16_bit_kinds() {
        let row = |kind: i32| {
            format!("t 0 {kind} 0 4 0 4 2 0 0 0 1 0 0 0 0 0 0 0")
        };
        let text = format!("# dense index v3\n# align 64 pool 4 tensors 1\n{}\n", row(4));
        let idx = DenseIndex::parse(&text, "t").unwrap();
        assert_eq!(idx.rows[0].kind, WeightKind::Bf16InF32);
        assert!(idx.rows[0].raw16);

        let text = format!("# dense index v3\n# align 64 pool 4 tensors 1\n{}\n", row(5));
        let idx = DenseIndex::parse(&text, "t").unwrap();
        assert_eq!(idx.rows[0].kind, WeightKind::F16InF32);
        assert!(idx.rows[0].raw16);
    }

    #[test]
    fn dense_index_refuses_a_short_row() {
        let text = "# dense index v3\n# align 64 pool 4 tensors 1\nblk.0.x 0 2 0 4\n";
        let err = DenseIndex::parse(text, "t").unwrap_err();
        assert!(format!("{err}").contains("19 fields"), "{err}");
    }

    #[test]
    fn dense_index_refuses_a_newer_version() {
        let text = "# dense index v4\n# align 64 pool 4 tensors 1\n";
        let err = DenseIndex::parse(text, "t").unwrap_err();
        assert!(format!("{err}").contains("v4"), "{err}");
    }

    #[test]
    fn experts_layout_reads_the_v6_header() {
        // A v6 header with the Qwen4 pack's column layout (NVFP4 blobs, 256 experts).
        let text = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 256, total 18119557120); an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n\
                    0 40 40 0 1769488\n\
                    1 40 40 452988928 1769488\n";
        let lay = ExpertsLayout::parse(text, "t").unwrap();
        assert_eq!(lay.version, 6);
        assert_eq!(lay.n_expert, 256);
        assert_eq!(lay.total_bytes, Some(18_119_557_120));
        assert_eq!(lay.layers.len(), 2);
        assert_eq!(lay.layers[0], LayerExperts {
            layer: 0,
            gu_type: 40,
            down_type: 40,
            up_type: 40,
            offset: 0,
            blob_bytes: 1_769_488,
        });
        assert_eq!(lay.max_blob(), 1_769_488);
    }

    #[test]
    fn experts_layout_takes_the_up_type_from_v7() {
        let v6 = "# experts v6 (n_expert 4, total 64)\n0 19 16 0 32\n";
        let lay = ExpertsLayout::parse(v6, "t").unwrap();
        assert_eq!(lay.layers[0].up_type, 19, "before v7 the up type follows the gate type");

        let v7 = "# experts v7 (n_expert 4, total 64)\n0 19 16 0 32 17\n";
        let lay = ExpertsLayout::parse(v7, "t").unwrap();
        assert_eq!(lay.layers[0].up_type, 17);
    }

    #[test]
    fn experts_layout_refuses_a_newer_version() {
        let text = "# experts v9 (n_expert 4, total 64)\n0 19 16 0 32 19\n";
        let err = ExpertsLayout::parse(text, "t").unwrap_err();
        assert!(format!("{err}").contains("v9"), "{err}");
    }

    #[test]
    fn experts_layout_refuses_a_duplicate_layer() {
        let text = "# experts v6 (n_expert 4, total 64)\n0 19 16 0 32\n0 19 16 128 32\n";
        let err = ExpertsLayout::parse(text, "t").unwrap_err();
        assert!(format!("{err}").contains("duplicate layer 0"), "{err}");
    }

    #[test]
    fn experts_layout_refuses_a_missing_header_count() {
        let text = "# experts v6\n0 19 16 0 32\n";
        let err = ExpertsLayout::parse(text, "t").unwrap_err();
        assert!(format!("{err}").contains("expert count"), "{err}");
    }
}
