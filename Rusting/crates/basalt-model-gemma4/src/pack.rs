//! Gemma 4 pack metadata, geometry and tensor table (`src/models/gemma4/pack.cpp`, `meta.hpp`).

use basalt_container::{ExpertsLayout, FileRange, MetaValue, ModelFile, PackMeta, TensorInfo};
use std::collections::HashMap;

pub const ARCH: &str = "gemma4";

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub info: TensorInfo,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ExpertLayer {
    pub gu_type: i32,
    pub down_type: i32,
    pub offset: u64,
    pub blob_bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub n_ff_pad: usize,
    pub n_head: usize,
    pub n_kv_swa: usize,
    pub n_kv_full: usize,
    pub hd_swa: usize,
    pub hd_full: usize,
    pub window: usize,
    pub k_eq_v: bool,
    pub rms_eps: f32,
    pub rope_base: f64,
    pub rope_base_swa: f64,
    pub partial_rotary: f32,
    pub softcap: f32,
    pub embed_scale: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub context_length: i64,
    pub swa: Vec<bool>,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerShape {
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub rot: usize,
    pub window: usize,
    pub one: bool,
}

impl Geometry {
    pub fn shape(&self, layer: usize) -> LayerShape {
        let w = self.swa[layer];
        let hd = if w { self.hd_swa } else { self.hd_full };
        let rot = if w {
            hd / 2
        } else {
            (self.partial_rotary * (hd as f32) / 2.0).round() as usize
        };
        LayerShape {
            n_head: self.n_head,
            n_kv: if w { self.n_kv_swa } else { self.n_kv_full },
            hd,
            rot,
            window: if w { self.window } else { 0 },
            one: !w && self.k_eq_v,
        }
    }

    pub fn moe(&self) -> bool {
        self.n_expert > 0
    }
}

pub struct Gemma4Pack {
    pub mf: ModelFile,
    pub meta: PackMeta,
    pub geometry: Geometry,
    pub tensors: HashMap<String, TensorEntry>,
    pub experts_layout: Option<ExpertsLayout>,
    pub experts_section: Option<basalt_container::FileRange>,
    pub experts_bytes_offset: u64,
}

fn kv_get<'a>(meta: &'a PackMeta, suffix: &str) -> Option<&'a MetaValue> {
    meta.kv(&format!("{ARCH}.{suffix}"))
}

fn kv_num(meta: &PackMeta, suffix: &str) -> f64 {
    kv_get(meta, suffix).and_then(MetaValue::as_f64).unwrap_or(0.0)
}

fn kv_u(meta: &PackMeta, suffix: &str) -> usize {
    kv_num(meta, suffix).max(0.0) as usize
}

fn kv_f(meta: &PackMeta, suffix: &str, default: f32) -> f32 {
    match kv_get(meta, suffix) {
        Some(v) => v.as_f64().map(|x| x as f32).unwrap_or(default),
        None => default,
    }
}

fn kv_bool(meta: &PackMeta, suffix: &str) -> bool {
    kv_get(meta, suffix).and_then(MetaValue::as_bool).unwrap_or(false)
}

fn kv_bool_array(meta: &PackMeta, suffix: &str) -> Result<Vec<bool>, String> {
    let v = kv_get(meta, suffix).ok_or_else(|| format!("meta.gguf_kv lacks {ARCH}.{suffix}"))?;
    let arr = v.as_array().ok_or_else(|| format!("{ARCH}.{suffix} is not an array"))?;
    Ok(arr
        .iter()
        .map(|x| x.as_bool().or_else(|| x.as_u64().map(|u| u != 0)).unwrap_or(false))
        .collect())
}

fn key_nz(meta: &PackMeta, suffix: &str) -> bool {
    match kv_get(meta, suffix) {
        Some(v) => v.as_u64().map(|u| u != 0).unwrap_or_else(|| v.as_f64().map(|f| f != 0.0).unwrap_or(false)),
        None => false,
    }
}

impl Gemma4Pack {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let mf = ModelFile::open_with(path, true).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let meta = PackMeta::load(&mf).map_err(|e| format!("{}: {e}", path.display()))?;
        let arch = meta.arch().unwrap_or("");
        if arch != ARCH {
            return Err(format!("{}: not a gemma4 pack (architecture is '{arch}')", path.display()));
        }
        for k in [
            "block_count",
            "embedding_length",
            "attention.head_count",
            "attention.sliding_window",
            "feed_forward_length",
        ] {
            if !key_nz(&meta, k) {
                return Err(format!("{ARCH}.{k} is missing or zero"));
            }
        }
        let swa = kv_bool_array(&meta, "attention.sliding_window_pattern")?;
        let n_layers = kv_u(&meta, "block_count");
        let n_vocab = meta
            .kv("tokenizer.ggml.tokens")
            .and_then(MetaValue::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        let mut tensors = HashMap::new();
        for t in &meta.gguf.tensors {
            let bytes = t.byte_len().ok_or_else(|| format!("tensor {} has an unsupported type or shape", t.name))?;
            tensors.insert(t.name.clone(), TensorEntry { info: t.clone(), bytes });
        }
        let n_ff_pad = tensors
            .get("blk.0.ffn_down.weight")
            .and_then(|t| t.info.shape.first().copied())
            .unwrap_or(0) as usize;
        let n_ff = kv_u(&meta, "feed_forward_length");
        if n_ff_pad < n_ff || n_ff_pad % 128 != 0 {
            return Err(format!(
                "the MLP's padded width {n_ff_pad} is not a multiple of 128 at least {n_ff}"
            ));
        }
        let geo = Geometry {
            n_layers,
            n_embd: kv_u(&meta, "embedding_length"),
            n_vocab,
            n_ff,
            n_ff_pad,
            n_head: kv_u(&meta, "attention.head_count"),
            n_kv_swa: kv_u(&meta, "attention.head_count_kv"),
            n_kv_full: kv_u(&meta, "attention.head_count_kv_full"),
            hd_swa: kv_u(&meta, "attention.key_length"),
            hd_full: kv_u(&meta, "attention.key_length_full"),
            window: kv_u(&meta, "attention.sliding_window"),
            k_eq_v: kv_bool(&meta, "attention.k_eq_v"),
            rms_eps: kv_f(&meta, "attention.layer_norm_rms_epsilon", 1e-6),
            rope_base: kv_num(&meta, "rope.freq_base").max(1.0),
            rope_base_swa: {
                let v = kv_num(&meta, "rope.freq_base_swa");
                if v > 0.0 { v } else { kv_num(&meta, "rope.freq_base").max(1.0) }
            },
            partial_rotary: kv_f(&meta, "rope.partial_rotary_factor", 1.0),
            softcap: kv_f(&meta, "final_logit_softcapping", 0.0),
            embed_scale: kv_f(&meta, "embedding_scale", 1.0),
            n_expert: kv_u(&meta, "expert_count"),
            n_used: kv_u(&meta, "expert_used_count"),
            n_ff_exp: kv_u(&meta, "expert_feed_forward_length"),
            context_length: kv_num(&meta, "context_length") as i64,
            swa,
        };
        if geo.n_layers == 0
            || geo.swa.len() != geo.n_layers
            || geo.n_vocab == 0
            || geo.n_embd % 128 != 0
            || geo.window == 0
            || geo.softcap <= 0.0
            || geo.embed_scale <= 0.0
        {
            return Err("meta.gguf_kv's gemma4 geometry is incomplete".into());
        }
        for l in 0..geo.n_layers {
            let s = geo.shape(l);
            if (s.hd != 256 && s.hd != 512)
                || s.n_kv < 1
                || geo.n_head % s.n_kv != 0
                || geo.n_head > 32
                || geo.n_head / s.n_kv > 16
            {
                return Err(format!("a Gemma 4 attention layout this engine does not run (layer {l})"));
            }
        }
        if geo.moe() && (geo.n_expert > 256 || geo.n_used > 16 || geo.n_ff_exp % 64 != 0) {
            return Err("a Gemma 4 expert layout this engine does not run".into());
        }
        let (experts_layout, experts_section, experts_bytes_offset) = if geo.moe() {
            let text = std::str::from_utf8(
                mf.section_bytes("experts.layout")
                    .map_err(|e| format!("experts.layout: {e}"))?,
            )
            .map_err(|e| format!("experts.layout: {e}"))?;
            let layout = ExpertsLayout::parse(text, "experts.layout").map_err(|e| format!("{e}"))?;
            if layout.layers.len() != geo.n_layers {
                return Err(format!(
                    "experts.layout lists {} layers, expected {}",
                    layout.layers.len(),
                    geo.n_layers
                ));
            }
            let range = mf.range("experts");
            if range.is_empty() {
                return Err("gemma4 pack has no experts section".into());
            }
            let sec = mf.find("experts").ok_or_else(|| "missing experts section".to_string())?;
            (Some(layout), Some(range), sec.offset)
        } else {
            (None, None, 0)
        };
        Ok(Self {
            mf,
            meta,
            geometry: geo,
            tensors,
            experts_layout,
            experts_section,
            experts_bytes_offset,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorEntry, String> {
        self.tensors.get(name).ok_or_else(|| format!("tensor '{name}' is missing"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let t = self.tensor(name)?;
        let range = FileRange::new(self.mf.path().to_path_buf(), t.info.offset, t.bytes);
        self.mf.range_slice(&range).map_err(|e| format!("tensor {name}: {e}"))
    }

    pub fn experts_bytes(&self) -> Result<&[u8], String> {
        let p = self.mf.path().to_path_buf();
        let r = FileRange::new(p, self.experts_bytes_offset, self.experts_section.as_ref().map(|r| r.bytes).unwrap_or(0));
        self.mf.range_slice(&r).map_err(|e| format!("experts section: {e}"))
    }

    pub fn expert_span(&self, layer: i64, expert: i64) -> Result<(usize, usize), String> {
        let layout = self.experts_layout.as_ref().ok_or_else(|| "no expert layout".to_string())?;
        if layer < 0 || layer as usize >= layout.layers.len() {
            return Err(format!("expert layer {layer} out of range"));
        }
        if expert < 0 || expert as usize >= layout.n_expert.max(0) as usize {
            return Err(format!("expert {expert} out of range"));
        }
        let l = layout.layers[layer as usize];
        let off = l.offset + expert as u64 * l.blob_bytes;
        let end = off.checked_add(l.blob_bytes).ok_or_else(|| "expert offset overflow".to_string())?;
        let sec = self.experts_section.as_ref().ok_or_else(|| "no experts section".to_string())?;
        if end > sec.bytes {
            return Err(format!("layer {layer} expert {expert} lies past the experts section"));
        }
        Ok((off as usize, l.blob_bytes as usize))
    }
}
