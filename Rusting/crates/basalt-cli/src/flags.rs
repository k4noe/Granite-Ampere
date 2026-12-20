//! Shared flag families: RoPE scaling (`src/model/rope_flags.cpp`) and MoE routing
//! (`src/model/route_flags.cpp`).

use crate::args::ArgCursor;
use crate::log;
use crate::options::{LossyFlag, Options, RopeFlags, RouteFlags, ROUTE_PRIOR_BARE, ROUTE_TAIL_SKIP_BARE};
use crate::util;

pub fn parse_rope_flag(a: &str, cur: &mut ArgCursor<'_>, r: &mut RopeFlags) -> bool {
    match a {
        "--rope-scaling" => r.kind = cur.next(a),
        "--rope-scale" => r.scale = util::atof(&cur.next(a)),
        "--rope-freq-base" => r.freq_base = util::atof(&cur.next(a)),
        "--rope-freq-scale" => r.freq_scale = util::atof(&cur.next(a)),
        "--yarn-orig-ctx" => r.orig_ctx = util::atof(&cur.next(a)),
        "--yarn-ext-factor" => r.ext_factor = util::atof(&cur.next(a)),
        "--yarn-attn-factor" => r.attn_factor = util::atof(&cur.next(a)),
        "--yarn-beta-fast" => r.beta_fast = util::atof(&cur.next(a)),
        "--yarn-beta-slow" => r.beta_slow = util::atof(&cur.next(a)),
        _ => return false,
    }
    true
}

pub fn check_rope_flags(r: &RopeFlags, area: &str) -> Option<i32> {
    if !r.kind.is_empty() && r.kind != "none" && r.kind != "linear" && r.kind != "yarn" {
        log::error(area, &format!("--rope-scaling must be none, linear or yarn (got '{}')", r.kind));
        return Some(2);
    }
    for v in [r.scale, r.freq_base, r.freq_scale, r.orig_ctx, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow] {
        if !v.is_finite() {
            log::error(area, &format!("a rope scaling knob is not a finite number ({})", util::c_g(v)));
            return Some(2);
        }
    }
    if r.scale != 0.0 && r.scale < 1.0 {
        log::error(area, &format!("--rope-scale {} must be >= 1 (it extends the context, not shrinks it)", util::c_g(r.scale)));
        return Some(2);
    }
    if r.freq_base != 0.0 && r.freq_base <= 1.0 {
        log::error(area, "--rope-freq-base must be a base above 1 (0 = the model's)");
        return Some(2);
    }
    if r.freq_scale < 0.0 || r.orig_ctx < 0.0 || r.ext_factor < -1.0 || r.attn_factor <= 0.0 || r.beta_fast <= 0.0 || r.beta_slow <= 0.0 {
        log::error(area, "invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, --yarn-orig-ctx 0 = default, the rest positive)");
        return Some(2);
    }
    None
}

pub fn parse_route_flag(a: &str, cur: &mut ArgCursor<'_>, r: &mut RouteFlags, code: &mut i32) -> bool {
    if a == "--route-tail-skip" {
        r.tail_skip = ROUTE_TAIL_SKIP_BARE;
        if let Some(nx) = cur.peek().map(str::to_owned) {
            if let Some(v) = util::strtol_full_i64(&nx) {
                cur.take();
                if v < 1 || v >= 16 {
                    log::error("basalt", "--route-tail-skip: R must be 1..k-1 (k: the model's routed experts per token)");
                    *code = 2;
                    return true;
                }
                r.tail_skip = v as i32;
            }
        }
    } else if a == "--route-prior" {
        r.prior = ROUTE_PRIOR_BARE;
        if let Some(nx) = cur.peek().map(str::to_owned) {
            if let Some(v) = util::strtof_full(&nx) {
                cur.take();
                if !(v > 0.0 && v <= 16.0) {
                    log::error("basalt", "--route-prior: LAMBDA must be in (0, 16]");
                    *code = 2;
                    return true;
                }
                r.prior = v;
            }
        }
    } else {
        return false;
    }
    true
}

pub fn finish_route_flags(o: &mut Options, top_k: i32, prior_bare: f32, area: &str) -> Option<i32> {
    let r = &mut o.route;
    if r.prior == ROUTE_PRIOR_BARE {
        r.prior = prior_bare;
    }
    if r.tail_skip != 0 {
        if top_k < 2 {
            log::error(area, "--route-tail-skip needs the model's routed experts per token");
            return Some(2);
        }
        if r.tail_skip == ROUTE_TAIL_SKIP_BARE {
            r.tail_skip = top_k - 1;
        }
        if r.tail_skip >= top_k {
            log::error(area, &format!("--route-tail-skip: R must be 1..{} (the model routes {} experts per token)", top_k - 1, top_k));
            return Some(2);
        }
    }
    if r.prior > 0.0 {
        o.lossy.push(LossyFlag {
            flag: "--route-prior".into(),
            effect: format!("--route-prior {} changes expert routing", util::c_g(r.prior as f64)),
        });
    }
    if r.tail_skip > 0 {
        o.lossy.push(LossyFlag {
            flag: "--route-tail-skip".into(),
            effect: format!("--route-tail-skip {} drops low-ranked missed experts", r.tail_skip),
        });
    }
    None
}

// ---- rope scaling resolution (used by qwen35 when it loads; kept here for parity) ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeScalingType {
    None,
    Linear,
    YaRN,
}

#[derive(Debug, Clone)]
pub struct RopeScaling {
    pub kind: RopeScalingType,
    pub freq_base: f64,
    pub factor: f64,
    pub freq_scale_in: f64,
    pub orig_ctx: f64,
    pub ext_factor: f64,
    pub attn_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

impl Default for RopeScaling {
    fn default() -> Self {
        Self {
            kind: RopeScalingType::None,
            freq_base: 1e7,
            factor: 1.0,
            freq_scale_in: 0.0,
            orig_ctx: 262144.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

impl RopeScaling {
    pub fn freq_scale(&self) -> f64 {
        if self.kind == RopeScalingType::None {
            return 1.0;
        }
        if self.freq_scale_in > 0.0 { self.freq_scale_in } else { 1.0 / self.factor }
    }

    pub fn mscale(&self) -> f64 {
        if self.ext_factor == 0.0 {
            return self.attn_factor;
        }
        self.attn_factor * (1.0 + 0.1 * (1.0 / self.freq_scale()).ln())
    }
}

pub fn rope_scaling_invalid(s: &RopeScaling) -> Option<&'static str> {
    if !s.freq_base.is_finite() || s.freq_base <= 1.0 {
        return Some("the frequency base must be a finite value above 1");
    }
    if s.kind == RopeScalingType::None {
        return None;
    }
    if !s.factor.is_finite() || s.factor < 1.0 {
        return Some("the scaling factor must be a finite value >= 1");
    }
    if !s.freq_scale_in.is_finite() || s.freq_scale_in < 0.0 {
        return Some("the frequency scale must be finite and positive (0 = 1/factor)");
    }
    let fs = s.freq_scale();
    if !fs.is_finite() || fs <= 0.0 {
        return Some("the resolved frequency scale must be a finite positive value");
    }
    let fsf = fs as f32;
    if !fsf.is_finite() || fsf <= 0.0 || !(1.0f32 / fsf).is_finite() {
        return Some("the resolved frequency scale must be a finite positive float32 value");
    }
    if !s.orig_ctx.is_finite() || s.orig_ctx < 1.0 {
        return Some("the original (trained) context must be finite and > 0");
    }
    if !s.ext_factor.is_finite() || s.ext_factor < 0.0 {
        return Some("the YaRN ext factor must be finite and >= 0");
    }
    let extf = s.ext_factor as f32;
    if !extf.is_finite() || extf < 0.0 || (s.ext_factor > 0.0 && extf == 0.0) {
        return Some("the YaRN ext factor must be a finite float32 value >= 0");
    }
    if !s.attn_factor.is_finite() || s.attn_factor <= 0.0 {
        return Some("the attention factor must be finite and > 0");
    }
    let attnf = s.attn_factor as f32;
    if !attnf.is_finite() || attnf <= 0.0 {
        return Some("the attention factor must be a finite float32 value > 0");
    }
    if !s.beta_fast.is_finite() || s.beta_fast <= 0.0 || !s.beta_slow.is_finite() || s.beta_slow <= 0.0 {
        return Some("the YaRN betas must be finite and > 0");
    }
    let ms = s.mscale();
    if !ms.is_finite() || ms <= 0.0 {
        return Some("the resolved magnitude correction must be finite and > 0");
    }
    let msf = if extf != 0.0 { attnf * (1.0 + 0.1 * (1.0f32 / fsf).ln()) } else { attnf };
    if !msf.is_finite() || msf <= 0.0 {
        return Some("the resolved magnitude correction must be a finite float32 value > 0");
    }
    None
}
