//! The Gemma 4 adapter (`src/models/gemma4/adapter.cpp`).

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::log;
use crate::options::Options;
use crate::util;

pub struct Gemma4Adapter;

impl super::Adapter for Gemma4Adapter {
    fn arch(&self) -> &'static str {
        "gemma4"
    }

    fn max_slots(&self) -> i32 {
        64
    }

    fn pooled_slots(&self, o: &Options) -> bool {
        o.kv_pool
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 0, split: 0, tensor: 0, peer_ada: false }
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<turn|>".into(), "<eos>".into(), "<|tool_response>".into()],
            turn: "<|turn>".into(),
            image_pad: "<|image|>".into(),
            video_pad: "<|video|>".into(),
            reply_role: "model".into(),
            system_role: String::new(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, _code: &mut i32) -> bool {
        if a == "--kv" {
            o.kv = cur.next("--kv");
        } else if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
        } else if a == "--suffix-draft" {
            o.suffix_draft = util::atoi(&cur.next("--suffix-draft"));
        } else if a == "--draft-log" {
            o.draft_log = cur.next("--draft-log");
        } else {
            return false;
        }
        true
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if !o.kv.is_empty() && o.kv != "fp16" && o.kv != "fp8" {
            log::error("basalt gemma4", &format!("--kv {}: the attention caches are fp16 (the default) or fp8", o.kv));
            return Some(2);
        }
        let kv = super::load_meta(&o.model).map(|(_, meta)| meta);
        let n = kv.as_ref().and_then(|m| super::gguf(m, "gemma4.assistant.draft_tokens")).cloned();
        let moe = kv
            .as_ref()
            .and_then(|m| m.json.get("gguf_kv"))
            .and_then(|kv| kv.get("gemma4.expert_count"))
            .is_some();
        if moe && !o.kv_pool {
            o.batch = o.batch.min(16);
        }
        if !o.spec_given {
            o.spec = match &n {
                Some(v) if v.is_number() => ((super::json_num_i64(v) as i32) + 1).min(16),
                _ => 0,
            };
        }
        if o.spec >= 2 && n.is_none() {
            log::warn("basalt gemma4", &format!("--spec {} off: the pack has no drafter", o.spec));
            o.spec = 0;
        }
        None
    }
}
