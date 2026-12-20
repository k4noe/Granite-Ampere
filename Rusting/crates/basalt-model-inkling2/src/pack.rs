//! Inkling 2 pack metadata, geometry, visits and tensor table (`src/models/inkling2/pack.cpp`).

use basalt_container::{ExpertsLayout, FileRange, MetaValue, ModelFile, PackMeta, TensorInfo};
use std::collections::HashMap;

pub const ARCH: &str = "inkling2";

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub info: TensorInfo,
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    pub slot: usize,
}

pub const K_PROJ_Q: usize = 6552;
pub const K_PROJ_KV: usize = 1056;
pub const K_ROW_K: usize = 6552;
pub const K_ROW_V: usize = 7608;
pub const K_PROJ: usize = 8664;

#[derive(Debug, Clone)]
pub struct Geometry {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub window: usize,
    pub rel: usize,
    pub extent: usize,
    pub conv: usize,
    pub block: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub expert_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub logit_softcap: f32,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub gate_rank: usize,
    pub context_length: i64,
    pub swa: Vec<bool>,
    pub visits: Vec<Visit>,
}

impl Geometry {
    pub fn looped(&self, l: usize) -> bool {
        l >= self.loop_start && l < self.loop_end
    }
    pub fn boundary(&self, l: usize) -> bool {
        self.block > 0 && l % self.block == 0
    }
}

pub fn loop_visits(layers: usize, start: usize, end: usize, passes: usize) -> Vec<Visit> {
    let mut v = Vec::new();
    for l in 0..start {
        v.push(Visit { layer: l, pass: 0, slot: l });
    }
    for p in 0..passes {
        for l in start..end {
            let slot = if p == 0 { l } else { layers + (p - 1) * (end - start) + (l - start) };
            v.push(Visit { layer: l, pass: p, slot });
        }
    }
    for l in end..layers {
        v.push(Visit { layer: l, pass: 0, slot: l });
    }
    v
}

pub struct Inkling2Pack {
    pub mf: ModelFile,
    pub meta: PackMeta,
    pub geometry: Geometry,
    pub tensors: HashMap<String, TensorEntry>,
    pub experts_layout: ExpertsLayout,
    pub experts_section: FileRange,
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

fn kv_bool_array(meta: &PackMeta, suffix: &str) -> Result<Vec<bool>, String> {
    let v = kv_get(meta, suffix).ok_or_else(|| format!("meta.gguf_kv lacks {ARCH}.{suffix}"))?;
    let arr = v.as_array().ok_or_else(|| format!("{ARCH}.{suffix} is not an array"))?;
    Ok(arr
        .iter()
        .map(|x| x.as_bool().or_else(|| x.as_u64().map(|u| u != 0)).unwrap_or(false))
        .collect())
}

impl Inkling2Pack {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let mf = ModelFile::open_with(path, true).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let meta = PackMeta::load(&mf).map_err(|e| format!("{}: {e}", path.display()))?;
        let arch = meta.arch().unwrap_or("");
        if arch != ARCH {
            return Err(format!("{}: not an inkling2 pack (architecture is '{arch}')", path.display()));
        }
        for k in [
            "block_count",
            "embedding_length",
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "loop.start",
            "loop.end",
            "loop.count",
            "attention.sliding_window",
        ] {
            if kv_num(&meta, k) == 0.0 {
                return Err(format!("{ARCH}.{k} is missing or zero"));
            }
        }
        let swa = kv_bool_array(&meta, "attention.sliding_window_pattern")?;
        let n_layers = kv_u(&meta, "block_count");
        let n_embd = kv_u(&meta, "embedding_length");
        let n_head = kv_u(&meta, "attention.head_count");
        let n_head_kv = kv_u(&meta, "attention.head_count_kv");
        let head_dim = kv_u(&meta, "attention.key_length");
        let rel = kv_u(&meta, "attention.relative_length");
        let extent = kv_u(&meta, "attention.relative_extent");
        let window = kv_u(&meta, "attention.sliding_window");
        let conv = kv_u(&meta, "shortconv.l_cache");
        let block = kv_u(&meta, "attn_res.block_size");
        let n_expert = kv_u(&meta, "expert_count");
        let n_used = kv_u(&meta, "expert_used_count");
        let n_ff_exp = kv_u(&meta, "expert_feed_forward_length");
        let loop_start = kv_u(&meta, "loop.start");
        let loop_end = kv_u(&meta, "loop.end");
        let loop_passes = kv_u(&meta, "loop.count").max(1);
        let gate_rank = kv_u(&meta, "loop.gate_rank");
        if n_layers == 0
            || swa.len() != n_layers
            || n_embd != 2304
            || n_head != 24
            || n_head_kv != 8
            || head_dim != 128
            || rel != 16
            || extent != 1024
            || window != extent
            || conv != 4
            || n_expert == 0
            || n_expert > 512
            || n_expert % 32 != 0
            || n_used == 0
            || n_used > 16
            || n_used > n_expert
            || n_ff_exp == 0
            || loop_start == 0
            || loop_start >= loop_end
            || loop_end > n_layers
            || loop_start % block != 0
            || loop_end % block != 0
            || gate_rank == 0
        {
            return Err("an Inkling 2 layout this engine does not run (width 2304, 24/8 heads of 128, relative 16 over 1024, window 1024, conv 4, loop on block boundaries)".into());
        }
        let n_vocab = meta
            .kv("tokenizer.ggml.tokens")
            .and_then(MetaValue::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if n_vocab == 0 {
            return Err("tokenizer.ggml.tokens is missing".into());
        }
        let mut tensors = HashMap::new();
        for t in &meta.gguf.tensors {
            let bytes = t.byte_len().ok_or_else(|| format!("tensor {} has an unsupported type or shape", t.name))?;
            tensors.insert(t.name.clone(), TensorEntry { info: t.clone(), bytes });
        }
        let text = std::str::from_utf8(
            mf.section_bytes("experts.layout").map_err(|e| format!("experts.layout: {e}"))?,
        )
        .map_err(|e| format!("experts.layout: {e}"))?;
        let layout = ExpertsLayout::parse(text, "experts.layout").map_err(|e| format!("{e}"))?;
        if layout.layers.len() != n_layers {
            return Err(format!("experts.layout lists {} layers, expected {n_layers}", layout.layers.len()));
        }
        let range = mf.range("experts");
        if range.is_empty() {
            return Err("inkling2 pack has no experts section".into());
        }
        let off = mf.find("experts").map(|s| s.offset).unwrap_or(0);
        let visits = loop_visits(n_layers, loop_start, loop_end, loop_passes);
        let geometry = Geometry {
            n_layers,
            n_embd,
            n_vocab,
            n_head,
            n_head_kv,
            head_dim,
            window,
            rel,
            extent,
            conv,
            block,
            qk_clip: kv_f(&meta, "attention.qk_clip", 22.627417),
            rel_clip: kv_f(&meta, "attention.relative_clip", 8.0),
            log_floor: kv_f(&meta, "attention.log_scale_floor", 8192.0),
            log_alpha: kv_f(&meta, "attention.log_scale_alpha", 0.1),
            rms_eps: kv_f(&meta, "attention.layer_norm_rms_epsilon", 1e-6),
            n_expert,
            n_used,
            n_ff_exp,
            expert_scale: kv_f(&meta, "expert_weights_scale", 1.0),
            gate_softcap: kv_f(&meta, "expert_gate_softcap", 0.0),
            up_softcap: kv_f(&meta, "expert_up_softcap", 0.0),
            logit_softcap: kv_f(&meta, "final_logit_softcapping", 0.0),
            loop_start,
            loop_end,
            loop_passes,
            gate_rank,
            context_length: kv_num(&meta, "context_length") as i64,
            swa,
            visits,
        };
        Ok(Self {
            mf,
            meta,
            geometry,
            tensors,
            experts_layout: layout,
            experts_section: range,
            experts_bytes_offset: off,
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
        let r = FileRange::new(p, self.experts_bytes_offset, self.experts_section.bytes);
        self.mf.range_slice(&r).map_err(|e| format!("experts section: {e}"))
    }

    pub fn expert_span(&self, layer: i64, expert: i64) -> Result<(usize, usize), String> {
        if layer < 0 || layer as usize >= self.experts_layout.layers.len() {
            return Err(format!("expert layer {layer} out of range"));
        }
        if expert < 0 || expert as usize >= self.geometry.n_expert {
            return Err(format!("expert {expert} out of range"));
        }
        let l = self.experts_layout.layers[layer as usize];
        let off = l.offset + expert as u64 * l.blob_bytes;
        let end = off.checked_add(l.blob_bytes).ok_or_else(|| "expert offset overflow".to_string())?;
        if end > self.experts_section.bytes {
            return Err(format!("layer {layer} expert {expert} lies past the experts section"));
        }
        Ok((off as usize, l.blob_bytes as usize))
    }
}
