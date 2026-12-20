//! The GLM-5.3-Flash adapter (`src/models/glm5next/adapter.cpp`), answering to `glm5next` and `glm5-next`.

use super::{GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::options::Options;
use crate::util;

pub struct Glm5NextAdapter {
    name: &'static str,
}

impl Glm5NextAdapter {
    pub fn new(name: &str) -> Self {
        Self { name: if name == "glm5-next" { "glm5-next" } else { "glm5next" } }
    }
}

impl super::Adapter for Glm5NextAdapter {
    fn arch(&self) -> &'static str {
        self.name
    }

    fn max_slots(&self) -> i32 {
        1
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 2, split: 0, tensor: 0, peer_ada: true }
    }

    fn token_names(&self) -> TokenNames {
        TokenNames {
            eos: vec!["<|endoftext|>".into(), "<|user|>".into(), "<|observation|>".into()],
            turn: "<|assistant|>".into(),
            image_pad: "<|image|>".into(),
            video_pad: "<|video|>".into(),
            reply_role: String::new(),
            system_role: String::new(),
        }
    }

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, _code: &mut i32) -> bool {
        if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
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
}
