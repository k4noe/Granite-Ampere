//! Debug/parity test: compare the first layers of the CUDA engine with the R4 CPU reference.
//! Ignored by default because it decodes the first layers' weights to FP32.

use basalt_container::{MetaValue, ModelFile};
use basalt_model_qwen4exp::{
    forward_layers, ngram_rows, PackWeights, PleConsts, Qwen4CudaEngine, RefMatrix, RefState, RefWeights,
};
use std::path::PathBuf;

fn pack_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BASALT_QWEN4_PACK") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    let default = PathBuf::from(r"C:\AI\Model\basalt\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt");
    default.exists().then_some(default)
}

fn load_named(rw: &mut RefWeights, pw: &PackWeights<'_>, name: &str) -> Result<(), String> {
    let r = pw.resolve(name)?;
    let data = r.decode()?;
    rw.set_matrix(name.to_string(), RefMatrix::new(r.rows, r.cols, data));
    Ok(())
}

fn try_load_expert(rw: &mut RefWeights, pw: &PackWeights<'_>, cfg: &basalt_model_qwen4exp::ModelGeometry, name: &str) -> bool {
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() != 6 || parts[0] != "blk" || parts[2] != "expert" {
        return false;
    }
    let Ok(l) = parts[1].parse::<i64>() else { return false };
    let Ok(e) = parts[3].parse::<i64>() else { return false };
    if !matches!(parts[4], "gate" | "up" | "down") {
        return false;
    }
    let hidden = cfg.n_embd as usize;
    let ff = cfg.n_ff as usize;
    let ex = pw.experts.as_ref().unwrap().decode_nvfp4_expert(l, e, hidden, ff).unwrap();
    rw.set_matrix(format!("blk.{l}.expert.{e}.gate.weight"), RefMatrix::new(ff, hidden, ex.gate_up[..ff * hidden].to_vec()));
    rw.set_matrix(format!("blk.{l}.expert.{e}.up.weight"), RefMatrix::new(ff, hidden, ex.gate_up[ff * hidden..].to_vec()));
    rw.set_matrix(format!("blk.{l}.expert.{e}.down.weight"), RefMatrix::new(hidden, ff, ex.down));
    true
}
#[test]
#[ignore]
fn cuda_matches_cpu_reference_first_three_layers() {
    let Some(path) = pack_path() else { return };
    if basalt_cuda::Device::new().is_err() {
        return;
    }
    let mf = ModelFile::open(&path).unwrap();
    let pw = PackWeights::open(&mf).unwrap();
    let cfg = pw.geometry.clone();
    let mut engine = Qwen4CudaEngine::new(pw, 16).unwrap();
    let logits = engine.forward_token(1).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
    let trace = engine.last_layer_trace();
    let routing = engine.last_routing();
    eprintln!("engine R after l0 first4: {:?}", &trace[0].1[..4]);
    eprintln!("engine routing l0: {:?}", routing[0].1);

    // Reopen because pw moved into engine; test opens separate weight view.
    let pw = PackWeights::open(&mf).unwrap();
    let mut rw = RefWeights::new();
    rw.rope_theta = pw.meta.kv_f64("qwen4exp.rope.freq_base").unwrap_or(10_000_000.0);
    // token 1 embedding as a two-row table.
    let mut emb = vec![0f32; cfg.n_embd as usize];
    pw.gguf_rows("token_embd.weight", &[1], &mut emb).unwrap();
    let mut table = vec![0f32; 2 * cfg.n_embd as usize];
    table[cfg.n_embd as usize..].copy_from_slice(&emb);
    rw.set_matrix("token_embd.weight", RefMatrix::new(2, cfg.n_embd as usize, table));

    // PLE constants from metadata and the 16 actual rows for token 1 with no predecessors.
    let arr = |key: &str| -> Vec<u64> {
        pw.meta
            .kv(key)
            .and_then(MetaValue::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    };
    let mult = arr("qwen4exp.ple.layer_multipliers");
    let vocab = arr("qwen4exp.ple.head_vocab_sizes");
    let offsets = arr("qwen4exp.ple.head_offsets");
    let eos = pw.meta.kv_i64("qwen4exp.ple.eos_token_id").unwrap_or(248044) as i32;
    let orig = PleConsts {
        mult: [mult[0], mult[1], mult[2]],
        vocab,
        offsets,
        eos,
    };
    let rows = ngram_rows(1, [-1, -1], &orig).unwrap();
    let head_dim = cfg.ple_dim as usize;
    let mut ple_rows = vec![0f32; 16 * head_dim];
    pw.gguf_rows("per_layer_token_embd.weight", &rows, &mut ple_rows).unwrap();
    let fake = PleConsts {
        mult: orig.mult,
        vocab: vec![1; 16],
        offsets: (0..16).map(|h| h as u64).collect(),
        eos,
    };
    rw.set_ple(fake, RefMatrix::new(16, head_dim, ple_rows));

    for l in 0..4 {
        for prefix in ["hc_attn", "hc_ffn"] {
            for suffix in ["norm.weight", "down.weight", "up.weight", "inject.weight"] {
                let name = format!("blk.{l}.{prefix}_{suffix}");
                load_named(&mut rw, &pw, &name).unwrap();
            }
        }
        if l == 3 {
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ] {
                let name = format!("blk.{l}.{suffix}");
                load_named(&mut rw, &pw, &name).unwrap();
            }
        } else {
            for suffix in [
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_out.weight",
                "ssm_conv1d.weight",
                "ssm_alpha.weight",
                "ssm_beta.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_norm.weight",
            ] {
                let name = format!("blk.{l}.{suffix}");
                load_named(&mut rw, &pw, &name).unwrap();
            }
        }
        for suffix in [
            "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            let name = format!("blk.{l}.{suffix}");
            load_named(&mut rw, &pw, &name).unwrap();
        }
        if l == 1 {
            for suffix in [
                "ple_key.weight",
                "ple_value.weight",
                "ple_norm_key.weight",
                "ple_norm_query.weight",
                "ple_norm_conv.weight",
                "ple_conv1d.weight",
            ] {
                let name = format!("blk.{l}.{suffix}");
                load_named(&mut rw, &pw, &name).unwrap();
            }
        }
    }

    // The CPU reference chooses its own router experts; load any missing expert on demand and retry.
    let cpu_r = loop {
        let mut st = RefState::new(&cfg);
        match forward_layers(&cfg, &rw, &mut st, 1, 0..4) {
            Ok(r) => break r,
            Err(e) => {
                if let Some(rest) = e.strip_prefix("reference forward: missing weight '") {
                    let name = rest.trim_end_matches('\'');
                    if try_load_expert(&mut rw, &pw, &cfg, name) {
                        continue;
                    }
                }
                panic!("CPU reference failed: {e}");
            }
        }
    };
    let _ = cpu_r;
    // Compare per-layer (re-run partial to inspect each layer).
    for layers in 1..=4 {
        let cpu = loop {
            let mut st = RefState::new(&cfg);
            match forward_layers(&cfg, &rw, &mut st, 1, 0..layers) {
                Ok(r) => break r,
                Err(e) => {
                    if let Some(rest) = e.strip_prefix("reference forward: missing weight '") {
                        let name = rest.trim_end_matches('\'');
                        if try_load_expert(&mut rw, &pw, &cfg, name) {
                            continue;
                        }
                    }
                    panic!("{e}");
                }
            }
        };
        let gpu = &trace[layers as usize - 1].1;
        let mut maxd = 0f32;
        let mut sumd = 0f32;
        for (a, b) in cpu.iter().zip(gpu) {
            let d = (a - b).abs();
            maxd = maxd.max(d);
            sumd += d;
        }
        let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
        eprintln!(
            "layer {}: cpu rms {:.5}, gpu rms {:.5}, max diff {:.6}, mean diff {:.6}, cpu first {:?}, gpu first {:?}",
            layers - 1,
            rms(&cpu),
            rms(gpu),
            maxd,
            sumd / cpu.len() as f32,
            &cpu[..4],
            &gpu[..4]
        );
    }
}


