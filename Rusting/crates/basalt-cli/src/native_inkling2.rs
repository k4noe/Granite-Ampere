//! Native Inkling 2 generation for `basalt-rust` (Phase R7).

use crate::log;
use crate::options::Options;
use basalt_model_inkling2::Inkling2CudaEngine;
use basalt_runtime::sampler::{Sampler, SamplerParams};
use std::io::Write;
use std::time::Instant;

pub fn generate_inkling2(o: &Options) -> i32 {
    if o.tokens.is_empty() {
        log::error("basalt generate", "--tokens is required");
        return 2;
    }
    if o.max_context <= 0 {
        log::error("basalt generate", "--max-context must be positive");
        return 2;
    }
    if o.tokens.len() as i64 + o.max_new.max(0) > o.max_context {
        log::error(
            "basalt generate",
            &format!(
                "prompt {} + max-new {} exceeds --max-context {}",
                o.tokens.len(),
                o.max_new.max(0),
                o.max_context
            ),
        );
        return 2;
    }
    let mut engine = match Inkling2CudaEngine::open(&o.model, o.max_context as usize) {
        Ok(e) => e,
        Err(e) => {
            log::error("basalt generate", &format!("{e}"));
            return 1;
        }
    };
    log::info("basalt generate", &format!("Rust CUDA backend: {}", engine.device().name()));

    let mut sampler = Sampler::new(SamplerParams {
        greedy: o.greedy || o.temperature <= 0.0,
        seed: o.seed,
        top_k: o.top_k,
        top_p: o.top_p,
        temperature: if o.greedy { 0.0 } else { o.temperature },
        min_p: 0.0,
        min_keep: 1,
        counter: 0,
    });
    let stop_ids: Vec<i64> = o.eos_ids.clone();
    let mut diag = if o.diag_logits.is_empty() {
        None
    } else {
        match std::fs::File::create(&o.diag_logits) {
            Ok(f) => Some(f),
            Err(e) => {
                log::error("basalt generate", &format!("cannot open --diag-logits {}: {e}", o.diag_logits));
                return 2;
            }
        }
    };

    let t_start = Instant::now();
    let mut logits = Vec::new();
    for &tok in &o.tokens {
        match engine.forward_token(tok) {
            Ok(v) => logits = v,
            Err(e) => {
                log::error("basalt generate", &format!("forward token {tok}: {e}"));
                return 1;
            }
        }
    }
    let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let decode_start = Instant::now();
    let mut produced: Vec<i64> = Vec::new();
    for step in 0..o.max_new.max(0) {
        if logits.is_empty() {
            log::error("basalt generate", "empty logits");
            return 1;
        }
        if let Some(f) = diag.as_mut() {
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for v in &logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            if let Err(e) = f.write_all(&bytes) {
                log::error("basalt generate", &format!("writing --diag-logits: {e}"));
                return 1;
            }
        }
        let tok = sampler.sample(&logits) as i64;
        produced.push(tok);
        let stop = (o.stop_eos || !stop_ids.is_empty()) && stop_ids.contains(&tok);
        if stop || step + 1 >= o.max_new {
            break;
        }
        match engine.forward_token(tok) {
            Ok(v) => logits = v,
            Err(e) => {
                log::error("basalt generate", &format!("forward token {tok}: {e}"));
                return 1;
            }
        }
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(f) = diag.as_mut() {
        let _ = f.flush();
    }
    print!("prompt  :");
    for &t in &o.tokens {
        print!(" {t}");
    }
    print!("\noutput  :");
    for &t in &produced {
        print!(" {t}");
    }
    println!();
    let decoded = produced.len() as f64;
    let per_tok = if decoded > 0.0 { decode_ms / decoded } else { 0.0 };
    println!(
        "decode                   {} tokens in {:.1} ms  ->  {:.2} tok/s",
        produced.len(),
        decode_ms,
        if per_tok > 0.0 { 1000.0 / per_tok } else { 0.0 }
    );
    if o.tokens.len() > 1 {
        let pre = (o.tokens.len() - 1) as f64;
        println!(
            "prefill                  {} tokens in {:.1} ms  ->  {:.2} tok/s",
            o.tokens.len() - 1,
            prefill_ms,
            if prefill_ms > 0.0 { 1000.0 * pre / prefill_ms } else { 0.0 }
        );
    }
    let st = engine.stats();
    log::info(
        "basalt generate",
        &format!(
            "expert cache: vram hits {} ram hits {} ssd loads {} ({} cached loads)",
            st.vram_hits, st.ram_hits, st.ssd_reads, st.expert_loads
        ),
    );
    log::info("basalt generate", &format!("cpu experts: {} in {:.1} ms", st.cpu_experts, st.cpu_ns as f64 / 1e6));
    0
}

