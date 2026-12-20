//! The Inkling 2 adapter (`src/models/inkling2/adapter.cpp`, `dspark.cpp`).

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::log;
use crate::options::Options;
use crate::util;

pub struct Inkling2Adapter;

impl Inkling2Adapter {
    fn dspark_parse_flag(a: &str, cur: &mut ArgCursor<'_>, o: &mut Options) -> bool {
        if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
        } else if a == "--suffix-draft" {
            o.suffix_draft = util::atoi(&cur.next("--suffix-draft"));
        } else if a == "--draft-log" {
            o.draft_log = cur.next("--draft-log");
        } else if a == "--draft-vocab" {
            o.exp_vars.push(("draft_vocab".into(), cur.next("--draft-vocab")));
        } else {
            return false;
        }
        true
    }

    fn dspark_finish_flags(o: &mut Options) {
        let kv = super::load_meta(&o.model).map(|(_, m)| m);
        let present = kv
            .as_ref()
            .and_then(|m| m.json.get("gguf_kv"))
            .map(|kv| kv.get("inkling2.dspark.block_count").is_some() || kv.get("inkling2.dflash2.block_count").is_some())
            .unwrap_or(false);
        if !o.spec_given {
            o.spec = if present { if o.suffix_draft > 0 { 16 } else { 8 } } else { 0 };
        }
        if o.spec >= 2 && !present {
            log::warn("basalt inkling2", &format!("--spec {} off: the pack has no drafter", o.spec));
            o.spec = 0;
        }
    }
}

impl super::Adapter for Inkling2Adapter {
    fn arch(&self) -> &'static str {
        "inkling2"
    }

    fn max_slots(&self) -> i32 {
        64
    }

    fn pooled_slots(&self, o: &Options) -> bool {
        o.kv_pool
    }

    fn reads_beside(&self, o: &Options) -> bool {
        o.gpu_mode.trim_matches(|c| c == ' ' || c == '\t').is_empty()
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 2, split: 2, tensor: 0, peer_ada: false }
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<|content_model_end_sampling|>".into()],
            turn: "<|message_user|>".into(),
            image_pad: "<|unused_200054|>".into(),
            video_pad: String::new(),
            reply_role: String::new(),
            system_role: String::new(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, _code: &mut i32) -> bool {
        if a == "--kv" {
            o.kv = cur.next("--kv");
            return true;
        }
        Self::dspark_parse_flag(a, cur, o)
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if !o.kv.is_empty() && o.kv != "fp16" && o.kv != "fp8" && o.kv != "int8" && o.kv != "nvfp4" {
            log::error(
                "basalt inkling2",
                &format!("--kv {}: the attention caches are fp16 (the default), fp8, int8 or nvfp4", o.kv),
            );
            return Some(2);
        }
        Self::dspark_finish_flags(o);
        None
    }
}
