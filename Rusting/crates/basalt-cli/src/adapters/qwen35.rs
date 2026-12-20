//! The Qwen3.5 dense hybrid and Qwen3.5-MoE adapter (`src/models/qwen35/adapter.cpp`).

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::flags;
use crate::log;
use crate::options::Options;
use crate::util;

pub struct Qwen35Adapter {
    moe: bool,
}

impl Qwen35Adapter {
    pub fn new(moe: bool) -> Self {
        Self { moe }
    }

    fn default_spec(&self) -> i32 {
        if self.moe { 8 } else { 16 }
    }

    fn has_drafter(path: &str) -> bool {
        let Some((_file, meta)) = super::load_meta(path) else {
            return false;
        };
        super::has_meta_tensor(&meta, "mtp.fc.weight") || super::has_meta_tensor(&meta, "dflash.fc.0.weight")
    }
}

impl super::Adapter for Qwen35Adapter {
    fn arch(&self) -> &'static str {
        if self.moe { "qwen35moe" } else { "qwen35" }
    }

    fn max_slots(&self) -> i32 {
        64
    }

    fn pooled_slots(&self, o: &Options) -> bool {
        let t = o.gpu_mode.trim_matches(|c| c == ' ' || c == '\t');
        let split = t == "split";
        o.kv_pool && o.kv_resident == 0 && !split
    }

    fn reads_beside(&self, o: &Options) -> bool {
        o.gpu_mode.trim_matches(|c| c == ' ' || c == '\t').is_empty()
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 2, split: 8, tensor: 0, peer_ada: false }
    }

    fn quality_window(&self) -> i32 {
        0
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<|endoftext|>".into(), "<|im_end|>".into()],
            turn: "<|im_start|>".into(),
            image_pad: "<|image_pad|>".into(),
            video_pad: "<|video_pad|>".into(),
            reply_role: "assistant".into(),
            system_role: "system".into(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, _code: &mut i32) -> bool {
        if flags::parse_rope_flag(a, cur, &mut o.rope) {
        } else if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
        } else if a == "--kv" {
            o.kv = cur.next("--kv");
        } else if a == "--kv-resident" {
            o.kv_resident = util::atoll(&cur.next("--kv-resident"));
        } else if a == "--suffix-draft" {
            o.suffix_draft = util::atoi(&cur.next("--suffix-draft")).max(0);
        } else if a == "--draft-log" {
            o.draft_log = cur.next("--draft-log");
        } else if a == "--diag-tree-verify" {
            o.dense_tree_check_set = true;
        } else {
            return false;
        }
        true
    }

    fn planned_spec(&self, o: &Options) -> i32 {
        if o.spec_given {
            return if o.spec >= 2 { o.spec } else { 0 };
        }
        if Self::has_drafter(&o.model) { self.default_spec() } else { 0 }
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if !o.kv.is_empty() && o.kv != "fp16" && o.kv != "int8" && o.kv != "nvfp4" && o.kv != "k8v5" {
            log::error("basalt qwen35", &format!("--kv {}: fp16 (the default), int8, nvfp4 or k8v5", o.kv));
            return Some(2);
        }
        if (o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0 {
            log::error("basalt qwen35", &format!("--kv {} keeps every cell on the card: leave --kv-resident off", o.kv));
            return Some(2);
        }
        if let Some(code) = flags::check_rope_flags(&o.rope, "basalt qwen35") {
            return Some(code);
        }
        if o.kv_resident < 0 {
            log::error(
                "basalt qwen35",
                &format!("--kv-resident {}: cells per attention layer kept in VRAM, or 0 (all)", o.kv_resident),
            );
            return Some(2);
        }
        let mut spec_limit = 16;
        if o.spec_given && o.spec > 16 && !self.moe {
            if let Some((_file, meta)) = super::load_meta(&o.model) {
                if super::has_meta_tensor(&meta, "dflash.selector.unary_scale") {
                    spec_limit = 32;
                }
            }
        }
        if o.spec_given && (o.spec < 0 || o.spec > spec_limit) {
            log::error("basalt qwen35", &format!("--spec {}: 0 (off) to {}", o.spec, spec_limit));
            return Some(2);
        }
        if !o.spec_given {
            o.spec = if Self::has_drafter(&o.model) { self.default_spec() } else { 0 };
        }
        if o.spec >= 2 && !Self::has_drafter(&o.model) {
            log::warn("basalt qwen35", &format!("--spec {} off: the pack has no drafter layer", o.spec));
            o.spec = 0;
        }
        None
    }
}
