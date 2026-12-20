//! The ERNIE-5.5-Flash adapter (`src/models/ernie55/adapter.cpp`).

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::flags;
use crate::log;
use crate::options::Options;
use crate::util;

pub struct Ernie55Adapter;

impl super::Adapter for Ernie55Adapter {
    fn arch(&self) -> &'static str {
        "ernie55"
    }

    fn max_slots(&self) -> i32 {
        1
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 4, split: 2, tensor: 0, peer_ada: false }
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<|ernie:im_end|>".into(), "<|ERNIE_MASK|>".into()],
            turn: "<|ernie:im_start|>".into(),
            image_pad: String::new(),
            video_pad: String::new(),
            reply_role: "assistant".into(),
            system_role: String::new(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, code: &mut i32) -> bool {
        if flags::parse_route_flag(a, cur, &mut o.route, code) {
            return true;
        }
        match a {
            "--kv" => o.kv = cur.next("--kv"),
            "--spec" => {
                o.spec = util::atoi(&cur.next("--spec"));
                o.spec_given = true;
            }
            "--suffix-draft" => o.suffix_draft = util::atoi(&cur.next("--suffix-draft")).max(0),
            "--draft-log" => o.draft_log = cur.next("--draft-log"),
            "--diag-rows" => o.diag_rows = util::atoi(&cur.next("--diag-rows")),
            "--draft-experts" => {
                let v = util::atoi(&cur.next("--draft-experts"));
                o.draft_experts = if v < 0 { -1 } else { v };
                o.draft_experts_given = true;
            }
            _ => return false,
        }
        true
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if !o.draft_experts_given {
            o.draft_experts = -1;
        }
        if o.kv.is_empty() {
            o.kv = "fp8".into();
        }
        if o.kv != "fp8" && o.kv != "fp16" {
            log::error("basalt ernie55", &format!("--kv {}: ERNIE-5.5 supports fp8 (default) or fp16", o.kv));
            return Some(2);
        }
        let opened = super::open_model(&o.model);
        let drafter = opened.as_ref().map(|f| super::has_section(f, "dspark")).unwrap_or(false);
        if !o.spec_given {
            o.spec = if drafter || o.suffix_draft > 0 { 8 } else { 0 };
            if opened.is_some() && !drafter {
                log::info(
                    "basalt ernie55",
                    &format!(
                        "no dspark section: {}",
                        if o.spec >= 2 { "prompt lookup" } else { "plain decode" }
                    ),
                );
            }
        }
        if o.spec >= 2 && o.spec_oracle.is_empty() && !drafter && o.suffix_draft <= 0 {
            log::warn("basalt ernie55", &format!("--spec {} off: the pack has no dspark section", o.spec));
            o.spec = 0;
        }
        let mut top_k = 0;
        if o.route.tail_skip != 0 || o.route.prior != 0.0 {
            if let Some((_f, meta)) = super::load_meta(&o.model) {
                if let Some(v) = super::gguf(&meta, "ernie55.expert_used_count") {
                    if v.is_number() {
                        top_k = super::json_num_i64(v) as i32;
                    }
                }
            }
        }
        flags::finish_route_flags(o, top_k, 0.05, "basalt ernie55")
    }
}
