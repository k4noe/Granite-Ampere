//! Structured conversion from the CLI `Options` into `basalt_runtime::SessionConfig` (Phase R2).

use crate::options::{Options, PoolAffinity, ScriptFilter};
use basalt_runtime::SessionConfig;

pub fn session_config_from_options(o: &Options) -> SessionConfig {
    let mut extra: Vec<String> = Vec::new();
    fn push_arg(extra: &mut Vec<String>, k: &str, v: &str) {
        extra.push(k.to_string());
        extra.push(v.to_string());
    }
    if !o.gpu.is_empty() {
        push_arg(&mut extra, "--gpu", &o.gpu);
    }
    if !o.gpu_mode.is_empty() {
        push_arg(&mut extra, "--gpu-mode", &o.gpu_mode);
    }
    if !o.gpu_share.is_empty() {
        push_arg(&mut extra, "--gpu-share", &o.gpu_share);
    }
    if !o.kv.is_empty() {
        push_arg(&mut extra, "--kv", &o.kv);
    }
    if o.kv_resident != 0 {
        push_arg(&mut extra, "--kv-resident", &o.kv_resident.to_string());
    }
    if o.spec_given {
        push_arg(&mut extra, "--spec", &o.spec.to_string());
    }
    if !o.spec_oracle.is_empty() {
        push_arg(&mut extra, "--spec-oracle", &o.spec_oracle);
    }
    if !o.expert_profile.is_empty() {
        push_arg(&mut extra, "--expert-profile", &o.expert_profile);
    }
    if o.expert_cache != 0 {
        push_arg(&mut extra, "--expert-cache", &o.expert_cache.to_string());
    }
    if o.vram_reserve_given {
        push_arg(&mut extra, "--vram-reserve-mib", &o.vram_reserve_mib.to_string());
    }
    if o.ram_reserve_mib != 2048 {
        push_arg(&mut extra, "--ram-reserve-mib", &o.ram_reserve_mib.to_string());
    }
    if o.ple_io != "direct" {
        push_arg(&mut extra, "--ple-io", &o.ple_io);
    }
    if o.no_prompt_skip {
        extra.push("--no-prompt-skip".into());
    }
    if o.serve {
        extra.push("--serve".into());
    }
    if o.reproducible {
        extra.push("--reproducible".into());
    }
    if o.pool_workers_given {
        push_arg(&mut extra, "--pool-workers", &o.pool_workers.to_string());
    }
    if o.pool_affinity_given {
        let v = match o.pool_affinity {
            PoolAffinity::Auto => "auto",
            PoolAffinity::PCores => "p-cores",
            PoolAffinity::All => "all",
        };
        push_arg(&mut extra, "--pool-affinity", v);
    }
    if o.script_filter != ScriptFilter::Off {
        let v = match o.script_filter {
            ScriptFilter::Auto => "auto",
            ScriptFilter::BanCjk => "ban-cjk",
            ScriptFilter::Off => "off",
        };
        push_arg(&mut extra, "--script-filter", v);
    }
    if o.more_samplers {
        push_arg(&mut extra, "--more-samplers", "on");
    }
    if !o.kv_pool {
        push_arg(&mut extra, "--kv-pool", "off");
    }
    if o.max_running > 0 {
        push_arg(&mut extra, "--max-running", &o.max_running.to_string());
    }
    if o.stall_seconds != 60 {
        push_arg(&mut extra, "--stall-seconds", &o.stall_seconds.to_string());
    }
    if o.peer_reserve_mib != 600 {
        push_arg(&mut extra, "--peer-reserve-mib", &o.peer_reserve_mib.to_string());
    }
    if o.resident_budget_given {
        let gib = o.resident_budget as f64 / 1073741824.0;
        push_arg(&mut extra, "--resident-budget-gib", &format!("{gib}"));
    }
    if o.turn_token_given {
        push_arg(&mut extra, "--turn-token", &o.turn_token.to_string());
    }
    if o.tail_role_token != -1 {
        push_arg(&mut extra, "--tail-role-token", &o.tail_role_token.to_string());
    }
    if o.prompt_cache != 6 {
        push_arg(&mut extra, "--prompt-cache", &o.prompt_cache.to_string());
    }
    if o.checkpoint_pool_mib != 4096 {
        push_arg(&mut extra, "--checkpoint-pool-mib", &o.checkpoint_pool_mib.to_string());
    }
    if o.conversation_cache_mib != 0 {
        push_arg(&mut extra, "--conversation-cache-mib", &o.conversation_cache_mib.to_string());
    }
    if o.conversation_cache_slots != 4 {
        push_arg(&mut extra, "--conversation-cache-slots", &o.conversation_cache_slots.to_string());
    }
    if o.conversation_cache_min_free_mib != 2560 {
        push_arg(&mut extra, "--conversation-cache-min-free-mib", &o.conversation_cache_min_free_mib.to_string());
    }
    if o.conversation_cache_min_tokens != 0 {
        push_arg(&mut extra, "--conversation-cache-min-tokens", &o.conversation_cache_min_tokens.to_string());
    }
    if o.conversation_cache_disk_min_tokens != -1 {
        push_arg(&mut extra, "--conversation-cache-disk-min-tokens", &o.conversation_cache_disk_min_tokens.to_string());
    }
    if !o.conversation_cache_dir.is_empty() {
        push_arg(&mut extra, "--conversation-cache-dir", &o.conversation_cache_dir);
    }
    if o.conversation_cache_disk_mib != 0 {
        push_arg(&mut extra, "--conversation-cache-disk-mib", &o.conversation_cache_disk_mib.to_string());
    }
    if o.conversation_cache_disk_queue_mib != 4096 {
        push_arg(&mut extra, "--conversation-cache-disk-queue-mib", &o.conversation_cache_disk_queue_mib.to_string());
    }
    if o.prompt_cache_root != 2048 {
        push_arg(&mut extra, "--prompt-cache-root", &o.prompt_cache_root.to_string());
    }
    if o.vision {
        extra.push(if o.vision_in_engine { "--vision".into() } else { "--vision-external".into() });
    }
    if o.grammar {
        push_arg(&mut extra, "--grammar", "on");
    }
    if o.prompt_cache_every != 16384 {
        push_arg(&mut extra, "--prompt-cache-every", &o.prompt_cache_every.to_string());
    }
    if o.short_read != 64 {
        push_arg(&mut extra, "--short-read", &o.short_read.to_string());
    }
    if o.mtp_window != 32768 {
        push_arg(&mut extra, "--mtp-window", &o.mtp_window.to_string());
    }
    if !o.drafter.is_empty() {
        push_arg(&mut extra, "--drafter", &o.drafter);
    }
    if !o.dmtp_weights.is_empty() && o.dmtp_weights != "nvfp4" {
        push_arg(&mut extra, "--dmtp-weights", &o.dmtp_weights);
    }
    if o.adapt_swaps_given {
        push_arg(&mut extra, "--adapt-swaps", &o.adapt_swaps.to_string());
    }
    if o.peer_adapt_swaps != -1 {
        push_arg(&mut extra, "--peer-adapt-swaps", &o.peer_adapt_swaps.to_string());
    }
    if o.adapt_every != 4 {
        push_arg(&mut extra, "--adapt-every", &o.adapt_every.to_string());
    }
    if o.adapt_decay != 0.7 {
        push_arg(&mut extra, "--adapt-decay", &o.adapt_decay.to_string());
    }
    if o.prefill_cpu_share != 0.6 {
        push_arg(&mut extra, "--prefill-cpu-share", &o.prefill_cpu_share.to_string());
    }
    if !o.dump_residual.is_empty() {
        push_arg(&mut extra, "--dump-residual", &o.dump_residual);
    }
    if !o.dump_mixed.is_empty() {
        push_arg(&mut extra, "--dump-mixed", &o.dump_mixed);
    }
    if !o.dump_routing.is_empty() {
        push_arg(&mut extra, "--dump-routing", &o.dump_routing);
    }
    if !o.draft_log.is_empty() {
        push_arg(&mut extra, "--draft-log", &o.draft_log);
    }
    if o.relaxed_drafting > 0.0 {
        push_arg(&mut extra, "--relaxed-drafting", &o.relaxed_drafting.to_string());
    }
    if o.resident_cpu_experts {
        extra.push("--resident-cpu-experts".into());
    }
    if o.mmap_experts {
        extra.push("--mmap-experts".into());
    }
    if o.resident_pin {
        extra.push("--resident-experts".into());
    }
    if o.rope != crate::options::RopeFlags::default() {
        if !o.rope.kind.is_empty() {
            push_arg(&mut extra, "--rope-scaling", &o.rope.kind);
        }
        if o.rope.scale != 0.0 {
            push_arg(&mut extra, "--rope-scale", &o.rope.scale.to_string());
        }
        if o.rope.freq_base != 0.0 {
            push_arg(&mut extra, "--rope-freq-base", &o.rope.freq_base.to_string());
        }
        if o.rope.freq_scale != 0.0 {
            push_arg(&mut extra, "--rope-freq-scale", &o.rope.freq_scale.to_string());
        }
        if o.rope.orig_ctx != 0.0 {
            push_arg(&mut extra, "--yarn-orig-ctx", &o.rope.orig_ctx.to_string());
        }
        if o.rope.ext_factor >= 0.0 {
            push_arg(&mut extra, "--yarn-ext-factor", &o.rope.ext_factor.to_string());
        }
        if o.rope.attn_factor != 1.0 {
            push_arg(&mut extra, "--yarn-attn-factor", &o.rope.attn_factor.to_string());
        }
        if o.rope.beta_fast != 32.0 {
            push_arg(&mut extra, "--yarn-beta-fast", &o.rope.beta_fast.to_string());
        }
        if o.rope.beta_slow != 1.0 {
            push_arg(&mut extra, "--yarn-beta-slow", &o.rope.beta_slow.to_string());
        }
    }
    if o.route.tail_skip != 0 {
        push_arg(&mut extra, "--route-tail-skip", &o.route.tail_skip.to_string());
    }
    if o.route.prior != 0.0 {
        push_arg(&mut extra, "--route-prior", &o.route.prior.to_string());
    }
    SessionConfig {
        model: o.model.clone(),
        tokens: o.tokens.clone(),
        max_new: o.max_new,
        max_context: o.max_context,
        greedy: o.greedy,
        seed: o.seed,
        top_k: o.top_k,
        top_p: o.top_p,
        temperature: o.temperature,
        stop_eos: o.stop_eos,
        eos_ids: o.eos_ids.clone(),
        diag_logits: if o.diag_logits.is_empty() { None } else { Some(o.diag_logits.clone().into()) },
        extra_args: extra,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_convert_to_structured_session_config() {
        let mut o = Options::default();
        o.model = "pack.basalt".into();
        o.tokens = vec![1, 2, 3];
        o.max_new = 8;
        o.max_context = 4096;
        o.greedy = false;
        o.seed = 42;
        o.stop_eos = true;
        o.eos_ids = vec![99];
        o.kv = "int8".into();
        o.diag_logits = "logits.bin".into();
        o.rope.kind = "yarn".into();
        o.route.prior = 0.5;
        let c = session_config_from_options(&o);
        assert_eq!(c.model, "pack.basalt");
        assert_eq!(c.tokens, vec![1, 2, 3]);
        assert_eq!(c.max_new, 8);
        assert_eq!(c.max_context, 4096);
        assert!(!c.greedy);
        assert_eq!(c.seed, 42);
        assert!(c.stop_eos);
        assert_eq!(c.eos_ids, vec![99]);
        assert_eq!(c.diag_logits, Some("logits.bin".into()));
        assert!(c.extra_args.windows(2).any(|w| w == ["--kv", "int8"]));
        assert!(c.extra_args.windows(2).any(|w| w == ["--rope-scaling", "yarn"]));
        assert!(c.extra_args.windows(2).any(|w| w == ["--route-prior", "0.5"]));
        let args = c.to_cli_args();
        assert!(args.windows(2).any(|w| w == ["--model", "pack.basalt"]));
        assert!(args.windows(2).any(|w| w == ["--tokens", "1,2,3"]));
        assert!(args.windows(2).any(|w| w == ["--seed", "42"]));
    }
}
