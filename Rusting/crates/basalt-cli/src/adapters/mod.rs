//! Independent model adapters: each model package's flag and metadata contract.

pub mod deepseek41;
pub mod ernie55;
pub mod gemma4;
pub mod glm5next;
pub mod hy4flash;
pub mod inkling2;
pub mod qwen35;
pub mod qwen4exp;

use crate::args::ArgCursor;
use crate::options::Options;
use basalt_container::{ModelFile, PackMeta};
use serde_json::Value;

/// The most cards each GPU mode takes; 0 for a mode the model does not run.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuModes {
    pub peer: i32,
    pub split: i32,
    pub tensor: i32,
    pub peer_ada: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TokenNames {
    pub eos: Vec<String>,
    pub turn: String,
    pub image_pad: String,
    pub video_pad: String,
    pub reply_role: String,
    pub system_role: String,
}

pub trait Adapter: Send + Sync {
    fn arch(&self) -> &'static str;
    fn max_slots(&self) -> i32;
    fn pooled_slots(&self, _o: &Options) -> bool {
        false
    }
    fn reads_beside(&self, _o: &Options) -> bool {
        true
    }
    fn blas_own_workspaces(&self) -> bool {
        false
    }
    fn gpu_modes(&self) -> GpuModes;
    fn quality_flags(&self) -> &'static str {
        ""
    }
    fn quality_window(&self) -> i32 {
        1
    }
    fn token_names(&self) -> TokenNames;
    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, code: &mut i32) -> bool;
    fn finish_flags(&self, _o: &mut Options) -> Option<i32> {
        None
    }
    fn planned_spec(&self, o: &Options) -> i32 {
        if o.spec >= 2 { o.spec } else { 0 }
    }
}

/// Opens a pack's header/section table (C++ `ModelFile::open`, no error log).
pub fn open_model(path: &str) -> Option<ModelFile> {
    if path.is_empty() {
        return None;
    }
    ModelFile::open_with(path, true).ok()
}

/// Loads a pack's meta section; `None` when the file or its meta is unreadable.
pub fn load_meta(path: &str) -> Option<(ModelFile, PackMeta)> {
    let file = open_model(path)?;
    let meta = PackMeta::load(&file).ok()?;
    Some((file, meta))
}

pub fn has_meta_tensor(meta: &PackMeta, name: &str) -> bool {
    meta.json.get("tensors").and_then(|t| t.get(name)).is_some()
}

pub fn has_section(file: &ModelFile, name: &str) -> bool {
    file.find(name).is_some()
}

pub fn gguf<'a>(meta: &'a PackMeta, key: &str) -> Option<&'a Value> {
    meta.json.get("gguf_kv").and_then(|v| v.get(key))
}

pub fn json_num_i64(v: &Value) -> i64 {
    v.as_i64().unwrap_or_else(|| v.as_u64().map(|u| u as i64).unwrap_or(0))
}

pub fn model_sources_dflash2_present(file: &ModelFile, meta: &PackMeta) -> bool {
    let mut names: Vec<String> = Vec::new();
    if let Some(sec) = meta.json.get("dflash2").and_then(|d| d.get("section")).and_then(Value::as_str) {
        if !sec.is_empty() {
            names.push(sec.to_string());
        }
    }
    names.push("dflash2".into());
    names.push("dflash2/data".into());
    for n in names {
        if let Some(s) = file.find(&n) {
            if s.bytes != 0 {
                return true;
            }
        }
    }
    false
}

pub fn section_nonempty(file: &ModelFile, name: &str) -> bool {
    file.find(name).map(|s| s.bytes != 0).unwrap_or(false)
}

/// All built-in adapters, registered under their architecture ids. Aliases (glm5-next, hy_v4_flash)
/// answer with the same adapter.
pub fn find_adapter(arch: &str) -> Option<Box<dyn Adapter>> {
    match arch {
        "deepseek41" => Some(Box::new(deepseek41::Deepseek41Adapter)),
        "ernie55" => Some(Box::new(ernie55::Ernie55Adapter)),
        "gemma4" => Some(Box::new(gemma4::Gemma4Adapter)),
        "glm5next" | "glm5-next" => Some(Box::new(glm5next::Glm5NextAdapter::new(arch))),
        "hy4flash" | "hy_v4_flash" => Some(Box::new(hy4flash::Hy4FlashAdapter::new(arch))),
        "inkling2" => Some(Box::new(inkling2::Inkling2Adapter)),
        "qwen35" => Some(Box::new(qwen35::Qwen35Adapter::new(false))),
        "qwen35moe" => Some(Box::new(qwen35::Qwen35Adapter::new(true))),
        "qwen4exp" => Some(Box::new(qwen4exp::Qwen4ExpAdapter)),
        _ => None,
    }
}

pub const KNOWN_MODELS: &str =
    "qwen4exp,deepseek41,qwen35,qwen35moe,hy4flash,inkling2,ernie55,gemma4,glm5next";
pub const BUILT_MODELS: &str =
    "qwen4exp,deepseek41,qwen35,qwen35moe,hy4flash,inkling2,ernie55,gemma4,glm5next";

/// Sorted registered architecture names (`model::adapter_names`).
pub fn adapter_names() -> Vec<&'static str> {
    vec!["deepseek41", "ernie55", "gemma4", "glm5next", "hy4flash", "inkling2", "qwen35", "qwen35moe", "qwen4exp"]
}

pub fn unavailable_architecture(arch: &str) -> String {
    let known: Vec<&str> = KNOWN_MODELS.split(',').collect();
    let built: Vec<&str> = BUILT_MODELS.split(',').collect();
    if known.contains(&arch) && !built.contains(&arch) {
        let held = built.join(";");
        let mut rebuild: Vec<&str> = Vec::new();
        for m in &known {
            if *m == arch || built.contains(m) {
                rebuild.push(m);
            }
        }
        format!(
            "architecture is '{arch}', a Basalt model this build left out (built with BASALT_MODELS={held}); rebuild with cmake -DBASALT_MODELS=\"{}\" to load it",
            rebuild.join(";")
        )
    } else {
        format!(
            "architecture is '{arch}', no model adapter is registered for it (known: {})",
            adapter_names().join(", ")
        )
    }
}
