//! Native Qwen4-Exp generation for `basalt-rust` (Phase R5).
//!
//! Runs the Rust SM86 CUDA engine directly instead of forwarding the command line to `basalt.exe`.
//! The CLI flag surface is still the shared `Options` parser; this module handles the generation
//! loop (prefill one token at a time, greedy or sampled selection, stop ids, diagnostics dumps).

use crate::log;
use crate::options::Options;
use basalt_container::ModelFile;
use basalt_model_qwen4exp::{PackWeights, Qwen4CudaEngine};
use basalt_runtime::{sampler::Sampler, sampler::SamplerParams};
use std::io::Write;
use std::time::Instant;

pub fn generate_qwen4(o: &Options) -> i32 {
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
    let mf = match ModelFile::open_with(&o.model, true) {
        Ok(f) => f,
        Err(e) => {
            log::error("basalt", &format!("--model: {e}"));
            return 2;
        }
    };
    let pw = match PackWeights::open(&mf) {
        Ok(p) => p,
        Err(e) => {
            log::error("basalt", &format!("--model: {e}"));
            return 2;
        }
    };
    if pw.geometry.dense() {
        log::error("basalt generate", "qwen4exp dense native generation is not implemented in the CUDA engine");
        return 1;
    }
    let mut engine = match Qwen4CudaEngine::new(pw, o.max_context as usize) {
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
    if !o.dump_residual.is_empty() {
        let (r, _) = engine.last_dumps();
        let mut bytes = Vec::with_capacity(8 + r.len() * 4);
        bytes.extend_from_slice(&(engine.geometry().hc as i32).to_le_bytes());
        bytes.extend_from_slice(&(engine.geometry().n_embd as i32).to_le_bytes());
        for v in &r {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&o.dump_residual, bytes) {
            log::error("basalt generate", &format!("cannot write --dump-residual {}: {e}", o.dump_residual));
            return 1;
        }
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
    0
}
