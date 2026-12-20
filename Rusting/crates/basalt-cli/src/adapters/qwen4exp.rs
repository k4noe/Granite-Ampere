//! The Qwen4-Exp / Qwen3.8-Flash-Next adapter (`src/models/qwen4exp/adapter.cpp`, `flags.cpp`).

use super::{gguf, GpuModes, TokenNames};
use crate::args::ArgCursor;
use crate::flags;
use crate::log;
use crate::options::{LossyFlag, Options};
use crate::util;
use basalt_container::ModelFile;
use serde_json::Value;

pub struct Qwen4ExpAdapter;

fn relaxed_drafting_default() -> f32 {
    0.5
}

impl super::Adapter for Qwen4ExpAdapter {
    fn arch(&self) -> &'static str {
        "qwen4exp"
    }

    fn max_slots(&self) -> i32 {
        64
    }

    fn pooled_slots(&self, o: &Options) -> bool {
        let t = o.gpu_mode.trim_matches(|c| c == ' ' || c == '\t');
        let split = t == "split";
        !split && o.kv_resident == 0 && !o.vram_elastic && o.max_context > 4096
    }

    fn reads_beside(&self, _o: &Options) -> bool {
        false
    }

    fn blas_own_workspaces(&self) -> bool {
        true
    }

    fn gpu_modes(&self) -> GpuModes {
        GpuModes { peer: 4, split: 8, tensor: 0, peer_ada: true }
    }

    fn quality_flags(&self) -> &'static str {
        "--spec 5 --adapt-swaps 0 --peer-adapt-swaps 0 --resident-experts"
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

    fn parse_flag(&self, a: &str, cur: &mut ArgCursor<'_>, o: &mut Options, code: &mut i32) -> bool {
        if flags::parse_rope_flag(a, cur, &mut o.rope) {
        } else if flags::parse_route_flag(a, cur, &mut o.route, code) {
        } else if a == "--prompt-cache-every" {
            o.prompt_cache_every = util::atoll(&cur.next("--prompt-cache-every")).max(0);
        } else if a == "--dump-residual" {
            o.dump_residual = cur.next("--dump-residual");
        } else if a == "--dump-mixed" {
            o.dump_mixed = cur.next("--dump-mixed");
        } else if a == "--dump-routing" {
            o.dump_routing = cur.next("--dump-routing");
        } else if a == "--ple-io" {
            o.ple_io = cur.next("--ple-io");
        } else if a == "--ple-row-cache" {
            o.ple_row_cache = util::atoll(&cur.next("--ple-row-cache"));
        } else if a == "--ple-inflight" {
            o.ple_inflight = util::atoi(&cur.next("--ple-inflight"));
        } else if a == "--ple-delay-us" {
            o.ple_delay_us = util::atof(&cur.next("--ple-delay-us"));
        } else if a == "--kv" {
            o.kv = cur.next("--kv");
        } else if a == "--kv-resident" {
            o.kv_resident = util::atoll(&cur.next("--kv-resident"));
        } else if a == "--no-capture" {
            o.no_capture = true;
        } else if a == "--no-pool" {
            o.no_pool = true;
        } else if a == "--diag-main-card-bits" {
            o.main_card_bits = true;
        } else if a == "--diag-fixed-experts" {
            o.diag_fixed_experts = true;
        } else if a == "--stage-timing" {
            o.stage_timing = true;
        } else if a == "--graph-only" {
            o.graph_only = true;
            o.generates = false;
        } else if a == "--gpu-only-full" {
            o.gpu_only_full = true;
        } else if a == "--prefill" {
            let v = cur.next("--prefill");
            o.prefill = v.clone();
            o.prefill_chunk = {
                // keep the stored value coherent for callers that inspect it
                if v == "auto" || v.starts_with("auto:") { 0 } else { util::atoll(&v) }
            };
            let want_max = if let Some(rest) = v.strip_prefix("auto:") { util::atoll(rest) } else { 8192 };
            let is_auto = v == "auto" || v.starts_with("auto:");
            let fit = v == "auto";
            o.prefill_auto_fit = fit;
            o.prefill_auto_max = if fit || want_max >= 65536 {
                65536
            } else if want_max >= 32768 {
                32768
            } else if want_max >= 16384 {
                16384
            } else {
                8192
            };
            o.prefill_chunk = if is_auto { o.prefill_auto_max } else { util::atoll(&v) };
            o.prefill_auto = is_auto;
        } else if a == "--vram-elastic" {
            o.vram_elastic = true;
        } else if a == "--release-vram-commit" {
            o.release_vram_commit = true;
        } else if a == "--vram-segment-mib" {
            o.vram_segment_mib = util::atoll(&cur.next("--vram-segment-mib"));
        } else if a == "--prefill-until" {
            o.prefill_until = util::atoll(&cur.next("--prefill-until"));
        } else if a == "--dump-final-r" {
            o.dump_final_r = cur.next("--dump-final-r");
        } else if a == "--spec" {
            o.spec = util::atoi(&cur.next("--spec"));
            o.spec_given = true;
        } else if a == "--spec-oracle" {
            o.spec_oracle = cur.next("--spec-oracle");
        } else if a == "--spec-corrupt" {
            o.spec_corrupt = util::atoi(&cur.next("--spec-corrupt"));
        } else if a == "--mtp-window" {
            o.mtp_window = util::atoll(&cur.next("--mtp-window"));
        } else if a == "--adapt-every" {
            o.adapt_every = util::atoi(&cur.next("--adapt-every"));
        } else if a == "--adapt-decay" {
            o.adapt_decay = util::atof(&cur.next("--adapt-decay")) as f32;
        } else if a == "--prefill-cpu-share" {
            o.prefill_cpu_share = util::atof(&cur.next("--prefill-cpu-share"));
        } else if a == "--relaxed-drafting" {
            o.relaxed_drafting = relaxed_drafting_default();
            if let Some(nx) = cur.peek().map(str::to_owned) {
                if let Some(v) = util::strtof_full(&nx) {
                    cur.take();
                    if !(v > 0.0 && v <= 1.0) {
                        log::error("basalt", "--relaxed-drafting: P must be in (0, 1]");
                        *code = 2;
                        return true;
                    }
                    o.relaxed_drafting = v;
                }
            }
        } else if a == "--short-read" {
            o.short_read = util::atoll(&cur.next("--short-read")).max(0);
        } else if a == "--suffix-draft" {
            o.suffix_draft = util::atoi(&cur.next("--suffix-draft")).max(0);
        } else if a == "--drafter" {
            o.drafter = cur.next("--drafter");
            if o.drafter != "mtp" && o.drafter != "dflash2" && o.drafter != "dmtp" {
                log::error("basalt", "--drafter: mtp, dflash2 or dmtp");
                *code = 2;
                return true;
            }
        } else if a == "--dmtp-weights" {
            o.dmtp_weights = cur.next("--dmtp-weights");
            if o.dmtp_weights != "bf16" && o.dmtp_weights != "nvfp4" {
                log::error("basalt", "--dmtp-weights: bf16 or nvfp4");
                *code = 2;
                return true;
            }
        } else if a == "--mtp-max-t" {
            o.mtp_max_t = util::atoi(&cur.next("--mtp-max-t")).max(0);
        } else if a == "--control-vector" {
            o.cvec_files.push((cur.next("--control-vector"), 1.0));
        } else if a == "--control-vector-scaled" {
            let list = cur.next("--control-vector-scaled");
            let mut parts: Vec<&str> = list.split(',').collect();
            if list.is_empty() {
                parts.clear();
            } else if list.ends_with(',') {
                parts.pop();
            }
            for item in parts {
                let colon = item.rfind(':');
                let mut bad = true;
                if let Some(c) = colon {
                    if c != 0 {
                        if let Some(sc) = util::strtof_full(&item[c + 1..]) {
                            o.cvec_files.push((item[..c].to_string(), sc));
                            bad = false;
                        }
                    }
                }
                if bad {
                    log::error("basalt", &format!("--control-vector-scaled: expected FILE:SCALE, got '{item}'"));
                    *code = 2;
                    return true;
                }
            }
        } else if a == "--control-vector-layer-range" {
            o.cvec_first = util::atoi(&cur.next("--control-vector-layer-range"));
            o.cvec_last = util::atoi(&cur.next("--control-vector-layer-range"));
        } else if a == "--cvec-mode" {
            let m = cur.next("--cvec-mode");
            if m == "project" {
                o.cvec_mode = 0;
            } else if m == "add" {
                o.cvec_mode = 1;
            } else {
                log::error("basalt", &format!("--cvec-mode: add or project, got '{m}'"));
                *code = 2;
                return true;
            }
        } else if a == "--cvec-dir" {
            let d = cur.next("--cvec-dir");
            if d == "per-layer" {
                o.cvec_single = -1;
            } else if let Some(rest) = d.strip_prefix("single:") {
                o.cvec_single = util::atoi(rest);
            } else {
                log::error("basalt", &format!("--cvec-dir: per-layer or single:L, got '{d}'"));
                *code = 2;
                return true;
            }
        } else if a == "--loop" {
            o.loop_path = cur.next("--loop");
        } else if a == "--loop-depth" {
            o.loop_depth = util::atoi(&cur.next("--loop-depth"));
        } else if a == "--loopcd-omega" {
            o.loopcd_omega = util::strtof_ignore(&cur.next("--loopcd-omega"));
        } else if a == "--loopcd-ref" {
            o.loopcd_ref = cur.next("--loopcd-ref");
        } else if a == "--loopcd-outlier-thresh" {
            o.loopcd_outlier_thresh = util::strtof_ignore(&cur.next("--loopcd-outlier-thresh"));
        } else if a == "--adapt-swaps" {
            o.adapt_swaps = util::atoi(&cur.next("--adapt-swaps"));
            o.adapt_swaps_given = true;
        } else if a == "--peer-exclusive" {
            o.peer_exclusive = true;
            o.peer_exclusive_given = true;
        } else if a == "--peer-adapt-swaps" {
            o.peer_adapt_swaps = util::atoi(&cur.next("--peer-adapt-swaps"));
        } else if a == "--expert-profile-save" {
            o.expert_profile_save = cur.next("--expert-profile-save");
        } else if a == "--expert-profile-save-every" {
            o.expert_profile_save_min = util::atof(&cur.next("--expert-profile-save-every"));
        } else if a == "--gpu-stages" {
            o.gpu_stages = true;
        } else if a == "--mmap-experts" {
            o.mmap_experts = true;
        } else if a == "--shared-expert-arena" {
            o.shared_expert_arena = cur.next("--shared-expert-arena");
        } else if a == "--resident-cpu-experts" {
            o.resident_cpu_experts = true;
            o.resident_cpu_explicit = true;
        } else if a == "--resident-experts" {
            o.mmap_experts = true;
            o.resident_cpu_experts = true;
            o.resident_pin = true;
            o.resident_soft = true;
            o.resident_headroom = 0;
        } else if a == "--stats" {
            o.stats = true;
        } else if a == "--profile" {
            o.profile = true;
        } else if a == "--wait-stats" {
            o.wait_stats = true;
        } else if a == "--force-zero-doorbell" {
            o.zero_doorbell = true;
        } else if a == "--decode-timing" {
            o.decode_timing = true;
        } else if a == "--draft-log" {
            o.draft_log = cur.next("--draft-log");
        } else if a == "--exp" {
            let list = cur.next("--exp");
            let bytes = list.as_bytes();
            let mut at = 0usize;
            while at < bytes.len() {
                let mut end = bytes[at..].iter().position(|&b| b == b',').map(|p| at + p).unwrap_or(bytes.len());
                if end > bytes.len() { end = bytes.len(); }
                let kv = &list[at..end];
                at = if end == bytes.len() { bytes.len() } else { end + 1 };
                let eq = kv.find('=');
                let (name, value) = match eq {
                    Some(e) if e != 0 => (&kv[..e], &kv[e + 1..]),
                    _ => {
                        log::error("basalt generate", "--exp needs NAME=VALUE");
                        *code = 2;
                        return true;
                    }
                };
                if name == "dmtp_case" {
                    o.exp_case = value.to_string();
                } else {
                    let v = util::atof(value);
                    o.exp.push((name.to_string(), v));
                }
            }
        } else {
            return false;
        }
        true
    }

    fn finish_flags(&self, o: &mut Options) -> Option<i32> {
        if o.diag_gpu_check {
            log::error(
                "basalt generate",
                "--diag-gpu-check does not run in Qwen3.8-Flash-Next's serving engine; tools/gpu_identity.py compares its greedy tokens",
            );
            return Some(2);
        }
        if o.diag_batch_check {
            o.serve = true;
        }
        if o.serve {
            o.batch = o.batch.max(1);
        }
        if o.resident_budget_given {
            o.mmap_experts = true;
            o.resident_cpu_experts = true;
            o.resident_pin = true;
            o.resident_headroom = 0;
        }
        if o.relaxed_drafting > 0.0 {
            o.lossy.push(LossyFlag {
                flag: "--relaxed-drafting".into(),
                effect: format!(
                    "--relaxed-drafting {} accepts draft tokens the model would not pick",
                    util::c_gf(o.relaxed_drafting)
                ),
            });
        }
        flags::finish_route_flags(o, 10, 0.5, "basalt")
    }

    fn planned_spec(&self, o: &Options) -> i32 {
        if o.spec_given {
            return if o.spec >= 2 { o.spec } else { 0 };
        }
        let Some((file, meta)) = super::load_meta(&o.model) else {
            return 0;
        };
        let dflash2 = super::model_sources_dflash2_present(&file, &meta);
        let mtp_dense = super::section_nonempty(&file, "mtp/dense");
        let mtp_dense_index = super::section_nonempty(&file, "mtp/dense.index");
        let mtp_experts = super::section_nonempty(&file, "mtp/experts");
        if dflash2 || (mtp_dense && mtp_dense_index && mtp_experts) { 8 } else { 0 }
    }
}

/// Keep the helper referenced (parity with the C++ adapter's `qwen4exp.*` key prefix).
#[allow(dead_code)]
fn _prefix(meta: &basalt_container::PackMeta) -> Option<&Value> {
    gguf(meta, "qwen4exp.block_count")
}

#[allow(dead_code)]
fn _unused(_: &ModelFile) {}
