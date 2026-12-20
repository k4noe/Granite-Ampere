//! Flag parsing (`src/program/cli/arguments.cpp`, `tokens.cpp`).

use crate::adapters;
use crate::help;
use crate::log;
use crate::options::{ConversationEviction, Options, PoolAffinity, ScriptFilter};
use crate::util;

/// The argument cursor a model's flags read values from (`model::FlagArgs`).
pub struct ArgCursor<'a> {
    pub args: &'a [String],
    pub i: usize,
}

impl<'a> ArgCursor<'a> {
    pub fn new(args: &'a [String], i: usize) -> Self {
        Self { args, i }
    }

    pub fn next(&mut self, what: &str) -> String {
        if self.i + 1 >= self.args.len() {
            log::error("basalt", &format!("{what} needs a value"));
            std::process::exit(2);
        }
        self.i += 1;
        self.args[self.i].clone()
    }

    pub fn peek(&self) -> Option<&str> {
        if self.i + 1 < self.args.len() { Some(self.args[self.i + 1].as_str()) } else { None }
    }

    pub fn take(&mut self) {
        self.i += 1;
    }
}

pub fn parse_i64_list(s: &str, out: &mut Vec<i64>) -> Result<(), String> {
    out.clear();
    let mut text = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == ',' { text.push(' '); } else { text.push(ch); }
    }
    for tok in text.split_ascii_whitespace() {
        let bytes = tok.as_bytes();
        let mut at = 0usize;
        if bytes.first() == Some(&b'-') { at = 1; }
        let mut ok = !bytes.is_empty() && !(at == bytes.len());
        let mut acc: i64 = 0;
        if ok {
            for &b in &bytes[at..] {
                if !b.is_ascii_digit() {
                    ok = false;
                    break;
                }
                acc = acc * 10 + (b - b'0') as i64;
                if acc > i32::MAX as i64 {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || bytes.first() == Some(&b'-') {
            out.clear();
            return Err("invalid token id: expected an integer in [0, 2147483647]".into());
        }
        out.push(acc);
    }
    if out.is_empty() {
        return Err("token list was empty".into());
    }
    Ok(())
}

pub fn load_tokens_file(path: &str, tokens: &mut Vec<i64>) -> Option<i32> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => {
            log::error("basalt", "cannot open token file");
            return Some(2);
        }
    };
    if bytes.contains(&0) {
        log::error("basalt", "malformed token file: ");
        return Some(2);
    }
    let text = String::from_utf8_lossy(&bytes);
    match parse_i64_list(&text, tokens) {
        Ok(()) => None,
        Err(e) => {
            log::error("basalt", &format!("malformed token file: {e}"));
            Some(2)
        }
    }
}

pub fn load_spec_oracle(path: &str, oracle: &mut Vec<i64>) -> Option<i32> {
    if path.is_empty() {
        return None;
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => {
            log::error("basalt generate", &format!("cannot read --spec-oracle {path}"));
            return Some(2);
        }
    };
    let text = String::from_utf8_lossy(&bytes);
    if text.as_bytes().contains(&0) || parse_i64_list(&text, oracle).is_err() {
        log::error("basalt generate", &format!("cannot read --spec-oracle {path}"));
        return Some(2);
    }
    None
}

pub fn resolve_batch_slots(max_running: i32, serve: bool, pooled: bool) -> i32 {
    if max_running > 1 {
        max_running
    } else if serve && pooled {
        1
    } else {
        0
    }
}

pub fn parse_options(args: &[String], o: &mut Options, adapter: Option<&dyn adapters::Adapter>) -> Option<i32> {
    let mut have_tokens = false;
    let batches = match adapter {
        None => true,
        Some(a) => a.max_slots() > 1,
    };
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].clone();
        let mut parsed = true;
        if a == "--help" || a == "-h" {
            help::usage();
            return Some(0);
        } else if a == "--model" {
            let mut cur = ArgCursor::new(args, i);
            o.model = cur.next("--model");
            i = cur.i;
        } else if a == "--tokens" {
            if have_tokens {
                log::error("basalt", "supply one token input only");
                return Some(2);
            }
            let mut cur = ArgCursor::new(args, i);
            let v = cur.next("--tokens");
            i = cur.i;
            let mut tokens = Vec::new();
            if let Err(e) = parse_i64_list(&v, &mut tokens) {
                log::error("basalt", &e);
                return Some(2);
            }
            o.tokens = tokens;
            have_tokens = true;
        } else if a == "--tokens-file" {
            if have_tokens {
                log::error("basalt", "supply one token input only");
                return Some(2);
            }
            let mut cur = ArgCursor::new(args, i);
            let v = cur.next("--tokens-file");
            i = cur.i;
            if let Some(code) = load_tokens_file(&v, &mut o.tokens) {
                return Some(code);
            }
            have_tokens = true;
        } else if a == "--max-new" {
            let mut cur = ArgCursor::new(args, i);
            o.max_new = util::atoll(&cur.next("--max-new"));
            i = cur.i;
        } else if a == "--max-context" {
            let mut cur = ArgCursor::new(args, i);
            o.max_context = util::atoll(&cur.next("--max-context"));
            i = cur.i;
        } else if a == "--diag-dump" {
            let mut cur = ArgCursor::new(args, i);
            o.diag_dump = cur.next("--diag-dump");
            i = cur.i;
        } else if a == "--diag-tier-ram" {
            let mut cur = ArgCursor::new(args, i);
            o.diag_tier_ram = util::atoi(&cur.next("--diag-tier-ram"));
            i = cur.i;
        } else if a == "--diag-tier-vram" {
            let mut cur = ArgCursor::new(args, i);
            o.diag_tier_vram = util::atoi(&cur.next("--diag-tier-vram"));
            i = cur.i;
        } else if a == "--diag-tier-frozen" {
            o.diag_tier_frozen = true;
        } else if a == "--diag-serial-prompt" {
            o.diag_serial_prompt = true;
        } else if a == "--diag-logits" {
            let mut cur = ArgCursor::new(args, i);
            o.diag_logits = cur.next("--diag-logits");
            i = cur.i;
        } else if a == "--diag-batch-check" {
            o.diag_batch_check = true;
        } else if a == "--diag-gpu-check" {
            o.diag_gpu_check = true;
        } else if a == "--diag-gpu-same" {
            o.diag_gpu_same = true;
        } else if a == "--diag-gpu-trace" {
            let mut cur = ArgCursor::new(args, i);
            o.diag_gpu_trace = cur.next("--diag-gpu-trace");
            i = cur.i;
        } else if a == "--diag-gpu-ref" {
            let mut cur = ArgCursor::new(args, i);
            o.diag_gpu_ref = cur.next("--diag-gpu-ref");
            i = cur.i;
        } else if a == "--image" {
            let mut cur = ArgCursor::new(args, i);
            o.images.push(cur.next("--image"));
            i = cur.i;
        } else if a == "--image-at" {
            let mut cur = ArgCursor::new(args, i);
            o.image_at.push(util::atoll(&cur.next("--image-at")));
            i = cur.i;
        } else if a == "--image-pad-id" {
            let mut cur = ArgCursor::new(args, i);
            o.image_pad_id = util::atoll(&cur.next("--image-pad-id"));
            o.image_pad_given = true;
            i = cur.i;
        } else if a == "--greedy" {
            o.greedy = true;
        } else if a == "--seed" {
            let mut cur = ArgCursor::new(args, i);
            let v = cur.next("--seed");
            i = cur.i;
            match util::from_chars_u64(&v) {
                Some(s) => {
                    o.seed = s;
                    o.greedy = false;
                }
                None => {
                    log::error("basalt", "--seed needs an unsigned 64-bit integer");
                    return Some(2);
                }
            }
        } else if a == "--top-k" {
            let mut cur = ArgCursor::new(args, i);
            o.top_k = util::atoi(&cur.next("--top-k"));
            i = cur.i;
        } else if a == "--top-p" {
            let mut cur = ArgCursor::new(args, i);
            let raw = cur.next("--top-p");
            i = cur.i;
            let ok = util::strtof_full(&raw).filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0);
            match ok {
                Some(v) => o.top_p = v,
                None => {
                    log::error("basalt", "--top-p needs a finite number in (0, 1]");
                    return Some(2);
                }
            }
        } else if a == "--temperature" {
            let mut cur = ArgCursor::new(args, i);
            let raw = cur.next("--temperature");
            i = cur.i;
            let ok = util::strtof_full(&raw).filter(|v| v.is_finite() && *v >= 0.0);
            match ok {
                Some(v) => o.temperature = v,
                None => {
                    log::error("basalt", "--temperature needs a finite number >= 0");
                    return Some(2);
                }
            }
        } else if a == "--pool-workers" {
            let mut cur = ArgCursor::new(args, i);
            o.pool_workers = util::atoi(&cur.next("--pool-workers"));
            o.pool_workers_given = true;
            i = cur.i;
        } else if a == "--pool-affinity" {
            let mut cur = ArgCursor::new(args, i);
            let v = cur.next("--pool-affinity");
            i = cur.i;
            o.pool_affinity_given = true;
            match v.as_str() {
                "auto" => o.pool_affinity = PoolAffinity::Auto,
                "p-cores" | "pcores" => o.pool_affinity = PoolAffinity::PCores,
                "all" => o.pool_affinity = PoolAffinity::All,
                _ => {
                    log::error("basalt generate", &format!("unknown --pool-affinity value '{v}' (expected auto, p-cores, or all)"));
                    return Some(2);
                }
            }
        } else {
            parsed = false;
        }

        if !parsed {
            if a == "--expert-cache" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--expert-cache");
                i = cur.i;
                o.expert_cache = if v == "auto" { -1 } else { util::atoi(&v) };
            } else if a == "--gpu" {
                let mut cur = ArgCursor::new(args, i);
                o.gpu = cur.next("--gpu");
                i = cur.i;
            } else if a == "--gpu-mode" {
                let mut cur = ArgCursor::new(args, i);
                o.gpu_mode = cur.next("--gpu-mode");
                i = cur.i;
            } else if a == "--gpu-share" {
                let mut cur = ArgCursor::new(args, i);
                o.gpu_share = cur.next("--gpu-share");
                i = cur.i;
            } else if a == "--gpu-plan" {
                o.gpu_plan = true;
            } else if a == "--diag-gpu-cut" {
                let mut cur = ArgCursor::new(args, i);
                o.diag_gpu_cut = util::atoi(&cur.next("--diag-gpu-cut"));
                i = cur.i;
            } else if a == "--ppl-base" {
                let mut cur = ArgCursor::new(args, i);
                o.ppl_base = cur.next("--ppl-base");
                i = cur.i;
            } else if a == "--ppl-out" {
                let mut cur = ArgCursor::new(args, i);
                o.ppl_out = cur.next("--ppl-out");
                i = cur.i;
            } else if a == "--vram-reserve-mib" {
                let mut cur = ArgCursor::new(args, i);
                o.vram_reserve_mib = util::atoi(&cur.next("--vram-reserve-mib"));
                o.vram_reserve_given = true;
                i = cur.i;
            } else if a == "--max-running" && batches {
                let mut cur = ArgCursor::new(args, i);
                o.max_running = util::atoi(&cur.next("--max-running")).max(0);
                i = cur.i;
            } else if a == "--grammar" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--grammar");
                i = cur.i;
                if v != "on" && v != "off" {
                    log::error("basalt", "--grammar: on or off");
                    return Some(2);
                }
                o.grammar = v == "on";
            } else if a == "--script-filter" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--script-filter");
                i = cur.i;
                match v.as_str() {
                    "auto" => o.script_filter = ScriptFilter::Auto,
                    "ban-cjk" => o.script_filter = ScriptFilter::BanCjk,
                    "off" => o.script_filter = ScriptFilter::Off,
                    _ => {
                        log::error("basalt", "--script-filter: auto, ban-cjk or off");
                        return Some(2);
                    }
                }
            } else if a == "--more-samplers" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--more-samplers");
                i = cur.i;
                if v != "on" && v != "off" {
                    log::error("basalt", "--more-samplers: on or off");
                    return Some(2);
                }
                o.more_samplers = v == "on";
            } else if a == "--kv-pool" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--kv-pool");
                i = cur.i;
                if v != "on" && v != "off" {
                    log::error("basalt", "--kv-pool: on or off");
                    return Some(2);
                }
                o.kv_pool = v == "on";
            } else if a == "--gap-warnings" || a.starts_with("--gap-warnings=") {
                o.gap_warnings = true;
                let eq = a.len() > 14 && a.as_bytes()[14] == b'=';
                let mut v = if eq { a[15..].to_string() } else { String::new() };
                if !eq && i + 1 < args.len() {
                    let nx = args[i + 1].clone();
                    if nx == "all" || util::strtod_full(&nx).is_some() {
                        v = nx;
                        i += 1;
                    }
                }
                if eq && v.is_empty() {
                    log::error("basalt", "--gap-warnings: N > 0 or all");
                    return Some(2);
                }
                if !v.is_empty() {
                    if v == "all" {
                        o.gap_warnings_all = true;
                    } else {
                        match util::strtod_full(&v) {
                            Some(bar) if bar.is_finite() && bar > 0.0 => o.gap_warnings_bar_ms = bar,
                            _ => {
                                log::error("basalt", "--gap-warnings: N > 0 or all");
                                return Some(2);
                            }
                        }
                    }
                }
            } else if a == "--trace-ring" || a.starts_with("--trace-ring=") {
                let eq = a.len() > 12 && a.as_bytes()[12] == b'=';
                let mut v = if eq { a[13..].to_string() } else { "10".to_string() };
                if !eq && i + 1 < args.len() {
                    let nx = args[i + 1].clone();
                    if util::strtod_full(&nx).is_some() {
                        v = nx;
                        i += 1;
                    }
                }
                match util::strtod_full(&v) {
                    Some(s) if s.is_finite() && s > 0.0 && s <= 60.0 => o.trace_ring_s = s,
                    _ => {
                        log::error("basalt", "--trace-ring: SECONDS in (0, 60]");
                        return Some(2);
                    }
                }
            } else if a == "--trace-gap-ms" || a.starts_with("--trace-gap-ms=") {
                let eq = a.len() > 14 && a.as_bytes()[14] == b'=';
                let v = if eq {
                    a[15..].to_string()
                } else if i + 1 < args.len() {
                    i += 1;
                    args[i].clone()
                } else {
                    String::new()
                };
                match util::strtod_full(&v) {
                    Some(ms) if ms.is_finite() && ms > 0.0 => o.trace_gap_ms = ms,
                    _ => {
                        log::error("basalt", "--trace-gap-ms: MS is a finite number > 0");
                        return Some(2);
                    }
                }
            } else if a == "--trace-dir" {
                let mut cur = ArgCursor::new(args, i);
                o.trace_dir = cur.next("--trace-dir");
                i = cur.i;
            } else if a == "--stop-eos" {
                o.stop_eos = true;
            } else if a == "--serve" {
                o.serve = true;
            } else if a == "--reproducible" {
                o.reproducible = true;
            } else if a == "--vision" {
                o.vision = true;
                o.vision_in_engine = true;
            } else if a == "--vision-external" {
                o.vision = true;
            } else if a == "--prompt-cache" {
                let mut cur = ArgCursor::new(args, i);
                o.prompt_cache = util::atoi(&cur.next("--prompt-cache")).max(0);
                i = cur.i;
            } else if a == "--conversation-cache-dir" {
                let mut cur = ArgCursor::new(args, i);
                o.conversation_cache_dir = cur.next("--conversation-cache-dir");
                i = cur.i;
            } else if a == "--conversation-cache-prefault-mib"
                || a == "--conversation-cache-mib"
                || a == "--conversation-cache-slots"
                || a == "--conversation-cache-min-free-mib"
                || a == "--conversation-cache-disk-mib"
                || a == "--conversation-cache-min-tokens"
                || a == "--conversation-cache-disk-min-tokens"
                || a == "--conversation-cache-disk-queue-mib"
                || a == "--ram-reserve-mib"
                || a == "--checkpoint-pool-mib"
            {
                let mut cur = ArgCursor::new(args, i);
                let value = cur.next(&a);
                i = cur.i;
                let limit = if a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens" || a == "--conversation-cache-disk-min-tokens" {
                    i32::MAX as i64
                } else {
                    i64::MAX / (1024 * 1024)
                };
                let number = match util::from_chars_i64(&value) {
                    Some(n) if n >= 0 && n <= limit => n,
                    _ => {
                        log::error("basalt", &format!("{a} needs a nonnegative integer within range"));
                        return Some(2);
                    }
                };
                match a.as_str() {
                    "--conversation-cache-prefault-mib" => o.conversation_cache_prefault_mib = number,
                    "--conversation-cache-mib" => o.conversation_cache_mib = number,
                    "--conversation-cache-min-free-mib" => o.conversation_cache_min_free_mib = number,
                    "--conversation-cache-disk-mib" => o.conversation_cache_disk_mib = number,
                    "--conversation-cache-disk-queue-mib" => o.conversation_cache_disk_queue_mib = number,
                    "--conversation-cache-min-tokens" => o.conversation_cache_min_tokens = number as i32,
                    "--conversation-cache-disk-min-tokens" => o.conversation_cache_disk_min_tokens = number as i32,
                    "--ram-reserve-mib" => o.ram_reserve_mib = number,
                    "--checkpoint-pool-mib" => o.checkpoint_pool_mib = number,
                    _ => o.conversation_cache_slots = number as i32,
                }
            } else if a == "--conversation-cache-eviction" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--conversation-cache-eviction");
                i = cur.i;
                match v.as_str() {
                    "lru" => o.conversation_cache_eviction = ConversationEviction::Lru,
                    "value" => o.conversation_cache_eviction = ConversationEviction::Value,
                    _ => {
                        log::error("basalt", "--conversation-cache-eviction: lru or value");
                        return Some(2);
                    }
                }
            } else if a == "--prompt-cache-root" {
                let mut cur = ArgCursor::new(args, i);
                o.prompt_cache_root = util::atoll(&cur.next("--prompt-cache-root")).max(0);
                i = cur.i;
            } else if a == "--stall-seconds" {
                let mut cur = ArgCursor::new(args, i);
                o.stall_seconds = util::atoi(&cur.next("--stall-seconds"));
                i = cur.i;
            } else if a == "--turn-token" {
                let mut cur = ArgCursor::new(args, i);
                o.turn_token = util::atoll(&cur.next("--turn-token"));
                o.turn_token_given = true;
                i = cur.i;
            } else if a == "--tail-role-token" {
                let mut cur = ArgCursor::new(args, i);
                o.tail_role_token = util::atoll(&cur.next("--tail-role-token"));
                i = cur.i;
            } else if a == "--eos-ids" {
                let mut cur = ArgCursor::new(args, i);
                let v = cur.next("--eos-ids");
                i = cur.i;
                let mut ids = Vec::new();
                if let Err(e) = parse_i64_list(&v, &mut ids) {
                    log::error("basalt", &format!("--eos-ids: {e}"));
                    return Some(2);
                }
                o.eos_ids = ids;
                o.stop_eos = true;
            } else if a == "--peer-reserve-mib" {
                let mut cur = ArgCursor::new(args, i);
                o.peer_reserve_mib = util::atoi(&cur.next("--peer-reserve-mib"));
                i = cur.i;
            } else if a == "--expert-profile" {
                let mut cur = ArgCursor::new(args, i);
                o.expert_profile = cur.next("--expert-profile");
                i = cur.i;
            } else if a == "--resident-budget-gib" {
                let mut cur = ArgCursor::new(args, i);
                let raw = cur.next("--resident-budget-gib");
                i = cur.i;
                let parsed = util::strtod_full(&raw).filter(|g| g.is_finite() && *g > 0.0 && *g <= (u64::MAX >> 30) as f64);
                match parsed {
                    Some(gib) => {
                        o.resident_budget = (gib * 1073741824.0) as u64;
                        o.resident_budget_given = true;
                    }
                    None => {
                        log::error("basalt generate", "--resident-budget-gib needs a finite number > 0");
                        return Some(2);
                    }
                }
            } else {
                let mut cur = ArgCursor::new(args, i);
                let mut code = 0;
                let ok = match adapter {
                    None => false,
                    Some(ad) => ad.parse_flag(&a, &mut cur, o, &mut code),
                };
                i = cur.i;
                if !ok {
                    log::error("basalt", &format!("unknown argument: {a}"));
                    help::usage();
                    return Some(2);
                }
                if code != 0 {
                    return Some(code);
                }
            }
        }
        i += 1;
    }

    // `basalt::platform::set_ram_reserve`: no-op here.
    if o.serve && o.ram_reserve_mib == 0 && !o.gpu_plan {
        log::warn("basalt", "RAM guard off (--ram-reserve-mib 0): low RAM can stop the engine or the machine");
    }
    if let Some(ad) = adapter {
        if ad.max_slots() > 1 {
            let pooled = ad.pooled_slots(o);
            o.batch = resolve_batch_slots(o.max_running, o.serve, pooled);
        }
        if let Some(code) = ad.finish_flags(o) {
            return Some(code);
        }
        if o.batch > ad.max_slots() {
            log::error(
                "basalt",
                &format!("--max-running {}: {} batches at most {} slots", o.batch, ad.arch(), ad.max_slots()),
            );
            return Some(2);
        }
    }
    if o.stall_seconds < 0 {
        log::error("basalt", &format!("--stall-seconds {}: a count of seconds, 0 = never", o.stall_seconds));
        return Some(2);
    }
    if !o.kv_pool && o.batch <= 1 {
        log::error(
            "basalt",
            "--kv-pool off takes --max-running 2 or more; with one slot leave it out (the default pool backs the slot's KV as its conversation grows)",
        );
        return Some(2);
    }
    if !o.lossy.is_empty() {
        log::warn("basalt", "lossy flags enabled, these flags will affect the accuracy of the served model");
        for f in &o.lossy {
            log::warn("basalt", &f.effect);
        }
    }
    None
}
