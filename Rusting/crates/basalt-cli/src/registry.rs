//! Matching a pack against the supported model shapes, and the quant rules
//! (`src/program/model_registry.cpp`, `src/models/registry_table.cpp`).

use crate::util;
use basalt_container::{ggml_type_name, ModelFile, PackMeta};
use serde_json::Value;
use std::collections::BTreeMap;

pub struct PackIdentity {
    pub known: bool,
    pub model: String,
    pub quant: String,
    pub community_kv: String,
}

impl Default for PackIdentity {
    fn default() -> Self {
        Self { known: false, model: "Unknown".into(), quant: "Unknown".into(), community_kv: String::new() }
    }
}

pub const UNKNOWN_LABEL: &str = "Unknown";
pub const ANY_SHAPE: i64 = -1;

pub struct ModelShape {
    pub model: &'static str,
    pub arch: &'static str,
    pub prefix: &'static str,
    pub layers: i64,
    pub width: i64,
    pub experts: i64,
    pub community_kv: &'static str,
    pub alt_arch: Option<&'static str>,
}

pub const K_SHAPES: &[ModelShape] = &[
    ModelShape { model: "Qwen4-35B-A3B", arch: "qwen4exp", prefix: "qwen4exp", layers: 40, width: 2048, experts: 256, community_kv: "", alt_arch: None },
    ModelShape { model: "Qwen3.8-Flash-Next", arch: "qwen4exp", prefix: "qwen4exp", layers: 48, width: 2560, experts: 512, community_kv: "", alt_arch: None },
    ModelShape { model: "Qwen3.6-35B-A3B", arch: "qwen35moe", prefix: "qwen35moe", layers: 40, width: 2048, experts: 256, community_kv: "", alt_arch: None },
    ModelShape { model: "Qwen3.8-27B", arch: "qwen35", prefix: "qwen35", layers: 64, width: 5120, experts: 0, community_kv: "", alt_arch: None },
    ModelShape { model: "Gemma-4-26B-A4B", arch: "gemma4", prefix: "gemma4", layers: 30, width: 2816, experts: 128, community_kv: "", alt_arch: None },
    ModelShape { model: "Gemma-4-31B", arch: "gemma4", prefix: "gemma4", layers: 60, width: 5376, experts: 0, community_kv: "", alt_arch: None },
    ModelShape { model: "Gemma-4-12B", arch: "gemma4", prefix: "gemma4", layers: 48, width: 3840, experts: 0, community_kv: "", alt_arch: None },
    ModelShape { model: "Inkling-2-Mini", arch: "inkling2", prefix: "inkling2", layers: 24, width: 2304, experts: 128, community_kv: "", alt_arch: None },
    ModelShape { model: "DeepSeek-V4.1-Flash", arch: "deepseek41", prefix: "deepseek41", layers: 40, width: 5120, experts: 384, community_kv: "fp8", alt_arch: None },
    ModelShape { model: "Hy4-flash", arch: "hy4flash", prefix: "hy_v4_flash", layers: 42, width: 3072, experts: 512, community_kv: "", alt_arch: Some("hy_v4_flash") },
    ModelShape { model: "ERNIE-5.5-Flash", arch: "ernie55", prefix: "ernie55", layers: 43, width: 4096, experts: 512, community_kv: "fp8", alt_arch: None },
    ModelShape { model: "GLM-5.3-Flash", arch: "glm5next", prefix: "glm5-next", layers: 46, width: 4096, experts: 288, community_kv: "", alt_arch: Some("glm5-next") },
];

fn kv_int(kv: &Value, key: &str) -> i64 {
    match kv.get(key) {
        Some(v) if v.is_number() => {
            if let Some(i) = v.as_i64() {
                i
            } else if let Some(u) = v.as_u64() {
                u as i64
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn shape_matches(want: i64, kv: &Value, key: &str) -> bool {
    want == ANY_SHAPE || kv_int(kv, key) == want
}

fn format_label(ty: &str) -> String {
    if ty == "NVFP4_PLANES" {
        return "NVFP4".into();
    }
    if ty == "F8_E4M3" || ty == "F8_E4M3_RAW" {
        return "FP8".into();
    }
    if let Some(rest) = ty.strip_prefix("EXL3_") {
        return format!("EXL3-{}", rest.replace('_', "."));
    }
    ty.to_string()
}

fn full_precision(ty: &str) -> bool {
    ty == "F32" || ty == "F16" || ty == "BF16"
}

fn heaviest(bytes: &BTreeMap<String, u64>) -> String {
    let mut best = String::new();
    let mut most = 0u64;
    for (ty, n) in bytes {
        if *n > most {
            best = ty.clone();
            most = *n;
        }
    }
    best
}

fn ud_tag(meta: &Value) -> String {
    let Some(s) = meta.get("name").and_then(Value::as_str) else {
        return String::new();
    };
    let Some(at) = s.find("UD-") else {
        return String::new();
    };
    let mut tag = s[at + 3..].to_string();
    if let Some(pos) = tag.find([' ', '\t']) {
        tag.truncate(pos);
    }
    tag
}

fn experts_quant(layout: &str, meta: &Value) -> String {
    let mut bytes: BTreeMap<String, u64> = BTreeMap::new();
    for line in layout.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 3 {
            continue;
        }
        let gu = fields[1];
        let blob = fields.get(4).copied().unwrap_or("");
        let (id, full) = util::strtoul_i64(gu);
        if !full || gu.is_empty() {
            continue;
        }
        let name = ggml_type_name(id as u32);
        if name.is_empty() || name == "?" || name == "UNKNOWN" {
            continue;
        }
        let n = util::strtoull_nonstrict(blob);
        *bytes.entry(name.to_string()).or_insert(0) += if n != 0 { n } else { 1 };
    }
    if bytes.len() > 1 {
        let tag = ud_tag(meta);
        if !tag.is_empty() {
            return tag;
        }
    }
    let mut total = 0u64;
    let mut most = 0u64;
    for n in bytes.values() {
        total = total.wrapping_add(*n);
        if *n > most {
            most = *n;
        }
    }
    if total == 0 || 2 * most <= total {
        return String::new();
    }
    heaviest(&bytes)
}

fn dense_quant(meta: &Value) -> String {
    let Some(tensors) = meta.get("tensors").and_then(Value::as_object) else {
        return String::new();
    };
    let mut quantized: BTreeMap<String, u64> = BTreeMap::new();
    let mut full: BTreeMap<String, u64> = BTreeMap::new();
    for (_name, t) in tensors {
        let Some(ty) = t.get("type").and_then(Value::as_str) else {
            continue;
        };
        let n = match t.get("bytes") {
            Some(v) if v.is_number() => v.as_u64().unwrap_or(0),
            _ => 1,
        };
        let map = if full_precision(ty) { &mut full } else { &mut quantized };
        *map.entry(ty.to_string()).or_insert(0) += n;
    }
    if quantized.is_empty() {
        heaviest(&full)
    } else {
        heaviest(&quantized)
    }
}

pub fn identify_pack_meta(meta: &Value, experts_layout: &str) -> PackIdentity {
    let mut id = PackIdentity::default();
    let Some(kv) = meta.get("gguf_kv").and_then(Value::as_object) else {
        return id;
    };
    let Some(arch) = kv.get("general.architecture").and_then(Value::as_str) else {
        return id;
    };
    let kv_val = Value::Object(kv.clone());
    for e in K_SHAPES {
        if arch != e.arch && Some(arch) != e.alt_arch {
            continue;
        }
        let p = format!("{}.", e.prefix);
        if !shape_matches(e.layers, &kv_val, &format!("{p}block_count"))
            || !shape_matches(e.width, &kv_val, &format!("{p}embedding_length"))
            || !shape_matches(e.experts, &kv_val, &format!("{p}expert_count"))
        {
            continue;
        }
        id.known = true;
        id.model = e.model.to_string();
        id.community_kv = e.community_kv.to_string();
        break;
    }
    let q = if !experts_layout.is_empty() {
        let q = experts_quant(experts_layout, meta);
        if q.is_empty() {
            id.quant = UNKNOWN_LABEL.into();
            return id;
        }
        q
    } else {
        dense_quant(meta)
    };
    if !q.is_empty() {
        id.quant = format_label(&q);
    }
    id
}

pub fn identify_pack(file: &ModelFile, meta: &PackMeta) -> PackIdentity {
    let mut layout = String::new();
    if file.find("experts.layout").is_some() {
        if let Ok(raw) = file.section_bytes("experts.layout") {
            layout = String::from_utf8_lossy(raw).into_owned();
        }
    }
    identify_pack_meta(&meta.json, &layout)
}
