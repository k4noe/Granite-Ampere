//! The DeepSeek-V4.1-Flash adapter (`src/models/deepseek41/adapter.cpp`, `context_policy.hpp`).

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::flags;
use crate::log;
use crate::options::Options;
use crate::util;

pub struct Deepseek41Adapter;

impl super::Adapter for Deepseek41Adapter {
    fn arch(&self) -> &'static str {
        "deepseek41"
    }

    fn max_slots(&self) -> i32 {
        64
    }

    fn pooled_slots(&self, _o: &Options) -> bool {
        true
    }

    fn reads_beside(&self, _o: &Options) -> bool {
        false
    }

    fn blas_own_workspaces(&self) -> bool {
        false
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 5, split: 2, tensor: 0, peer_ada: true }
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<｜end▁of▁sentence｜>".into()],
            turn: "<｜User｜>".into(),
            image_pad: "<｜deepseek_image｜>".into(),
            video_pad: String::new(),
            reply_role: String::new(),
            system_role: String::new(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, code: &mut i32) -> bool {
        if flags::parse_route_flag(a, cur, &mut o.route, code) {
        } else if a == "--no-prompt-skip" {
            o.no_prompt_skip = true;
        } else if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
        } else if a == "--suffix-draft" {
            o.suffix_draft = util::atoi(&cur.next("--suffix-draft")).max(0);
        } else if a == "--spec-oracle" {
            o.spec_oracle = cur.next("--spec-oracle");
        } else if a == "--kv" {
            o.kv = cur.next("--kv");
        } else if a == "--ple-io" {
            o.ple_io = cur.next("--ple-io");
        } else if a == "--draft-experts" {
            o.draft_experts = util::atoi(&cur.next("--draft-experts"));
        } else if a == "--diag-drafter-gpu" {
            o.drafter_device = util::atoi(&cur.next("--diag-drafter-gpu"));
        } else if a == "--diag-teacher" {
            o.diag_teacher = true;
        } else if a == "--draft-log" {
            o.draft_log = cur.next("--draft-log");
        } else {
            return false;
        }
        true
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if o.kv.is_empty() {
            o.kv = "fp8".into();
        }
        if o.kv != "fp8" && o.kv != "fp16" {
            log::error(
                "basalt deepseek41",
                &format!(
                    "--kv {}: DeepSeek's caches are fp8 (the default: FP8 window rows, FP4 compressed rows and index keys) or fp16",
                    o.kv
                ),
            );
            return Some(2);
        }
        if o.ple_io != "direct" && o.ple_io != "ram" {
            log::error("basalt deepseek41", &format!("--ple-io {}: direct (the default) or ram", o.ple_io));
            return Some(2);
        }
        if !o.kv_pool {
            log::error("basalt deepseek41", "--kv-pool off: DeepSeek's caches always back from each card's KV pool");
            return Some(2);
        }
        if o.draft_experts < 0 || o.draft_experts > 128 || o.draft_experts % 32 != 0 {
            log::error(
                "basalt deepseek41",
                &format!("--draft-experts {}: 32, 64, 96 or 128, or 0 for all", o.draft_experts),
            );
            return Some(2);
        }
        let opened = super::open_model(&o.model);
        let drafter = opened.as_ref().map(|f| super::has_section(f, "dspark/gguf")).unwrap_or(false);
        const K_MAX_T: i32 = 8;
        const K_DSPARK_BLOCK: i32 = 5;
        if !o.spec_given {
            o.spec = if drafter {
                if o.suffix_draft > 0 { K_MAX_T } else { K_DSPARK_BLOCK + 1 }
            } else if o.suffix_draft > 0 {
                K_MAX_T
            } else {
                0
            };
            if opened.is_some() && !drafter {
                log::info(
                    "basalt deepseek41",
                    &format!(
                        "no dspark/gguf section: {}",
                        if o.spec >= 2 { "prompt lookup" } else { "plain decode" }
                    ),
                );
            }
        }
        if o.spec >= 2 && o.spec_oracle.is_empty() && !drafter && o.suffix_draft <= 0 {
            log::warn("basalt deepseek41", &format!("--spec {} off: the pack has no dspark/gguf section", o.spec));
            o.spec = 0;
        }
        let meta = if opened.is_some() {
            o.model.as_str()
        } else {
            ""
        };
        let loaded = if meta.is_empty() { None } else { super::load_meta(&o.model) };
        let mut top_k = 0;
        if loaded.is_some() && (o.route.tail_skip != 0 || o.route.prior != 0.0) {
            if let Some(v) = loaded.as_ref().unwrap().1.json.get("geometry").and_then(|g| g.get("expert_used_count")) {
                if v.is_number() {
                    top_k = super::json_num_i64(v) as i32;
                }
            }
        }
        if let Some(c) = flags::finish_route_flags(o, top_k, 0.1, "basalt deepseek41") {
            return Some(c);
        }
        let Some((_f, m)) = loaded else {
            return None;
        };
        let native = super::gguf(&m, "deepseek41.context_length")
            .filter(|v| v.is_number())
            .map(super::json_num_i64)
            .unwrap_or(0);
        let native = if native <= 0 { 8192 } else { native };
        if o.max_context < 1024 {
            log::error(
                "basalt deepseek41",
                &format!("--max-context {} is below the least DeepSeek context, 1024", o.max_context),
            );
            return Some(2);
        }
        if o.max_context > native {
            log::error(
                "basalt deepseek41",
                &format!("--max-context {} is past the model's maximum context of {} tokens", o.max_context, native),
            );
            return Some(2);
        }
        None
    }
}
