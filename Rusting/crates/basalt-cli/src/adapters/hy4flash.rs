//! The Hy4-flash adapter (`src/models/hy4flash/adapter.cpp`, `dfly_meta.cpp`).
//! Answers to `hy4flash` and to the GGUF architecture name `hy_v4_flash`.

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::flags;
use crate::log;
use crate::options::Options;
use crate::util;

pub struct Hy4FlashAdapter {
    name: &'static str,
}

impl Hy4FlashAdapter {
    pub fn new(name: &str) -> Self {
        // The alias is only ever `hy_v4_flash`; keep a static spelling for `arch()`.
        let name = if name == "hy_v4_flash" { "hy_v4_flash" } else { "hy4flash" };
        Self { name }
    }

    fn dfly_parse_flag(a: &str, cur: &mut ArgCursor<'_>, o: &mut Options) -> bool {
        if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
        } else if a == "--suffix-draft" {
            o.suffix_draft = util::atoi(&cur.next("--suffix-draft")).max(0);
        } else if a == "--spec-oracle" {
            o.spec_oracle = cur.next("--spec-oracle");
        } else if a == "--diag-teacher" {
            o.diag_teacher = true;
        } else if a == "--draft-log" {
            o.draft_log = cur.next("--draft-log");
        } else {
            return false;
        }
        true
    }

    fn dfly_finish_flags(o: &mut Options) {
        let opened = super::open_model(&o.model);
        let drafter = opened.as_ref().map(|f| super::has_section(f, "dfly")).unwrap_or(false);
        if !o.spec_given {
            o.spec = if drafter {
                if o.suffix_draft > 0 { 8 } else { 6 }
            } else if o.suffix_draft > 0 {
                8
            } else {
                0
            };
            if opened.is_some() && !drafter {
                log::info(
                    "basalt hy4flash",
                    &format!(
                        "no dfly section: {}",
                        if o.spec >= 2 { "prompt lookup" } else { "plain decode" }
                    ),
                );
            }
        }
        if o.spec >= 2 && o.spec_oracle.is_empty() && !drafter && o.suffix_draft <= 0 {
            log::warn("basalt hy4flash", &format!("--spec {} off: the pack has no dfly section", o.spec));
            o.spec = 0;
        }
    }
}

impl super::Adapter for Hy4FlashAdapter {
    fn arch(&self) -> &'static str {
        self.name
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

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 4, split: 2, tensor: 0, peer_ada: true }
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<｜hy_end:*｜>".into()],
            turn: "<｜hy_start:*｜>".into(),
            image_pad: "<｜hy_image▁pad:*｜>".into(),
            video_pad: String::new(),
            reply_role: String::new(),
            system_role: String::new(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, code: &mut i32) -> bool {
        if flags::parse_route_flag(a, cur, &mut o.route, code) {
            return true;
        }
        if a == "--diag-rows" {
            o.diag_rows = util::atoi(&cur.next("--diag-rows"));
            return true;
        }
        if a == "--kv" {
            o.kv = cur.next("--kv");
            return true;
        }
        if a == "--ple-io" {
            o.ple_io = cur.next("--ple-io");
            return true;
        }
        Self::dfly_parse_flag(a, cur, o)
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if !o.kv.is_empty() && o.kv != "fp16" && o.kv != "fp8" && o.kv != "f32" {
            log::error("basalt hy4flash", &format!("--kv {}: the latent caches are fp16 (the default) or fp8", o.kv));
            return Some(2);
        }
        if o.ple_io != "direct" && o.ple_io != "ram" {
            log::error("basalt hy4flash", &format!("--ple-io {}: direct (the default) or ram", o.ple_io));
            return Some(2);
        }
        if !o.kv_pool {
            log::error("basalt hy4flash", "--kv-pool off: Hy4-flash's caches always back from each card's KV pool");
            return Some(2);
        }
        Self::dfly_finish_flags(o);
        let mut top_k = 0;
        if o.route.tail_skip != 0 || o.route.prior != 0.0 {
            if let Some((_f, meta)) = super::load_meta(&o.model) {
                if let Some(v) = meta.json.get("geometry").and_then(|g| g.get("expert_used_count")) {
                    if v.is_number() {
                        top_k = super::json_num_i64(v) as i32;
                    }
                }
            }
        }
        flags::finish_route_flags(o, top_k, 0.01, "basalt hy4flash")
    }
}
