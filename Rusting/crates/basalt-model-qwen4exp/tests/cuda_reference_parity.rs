//! End-to-end greedy-token parity of the Rust SM86 CUDA engine against the reference `basalt.exe`.
//! Ignored by default (the reference engine loads the 39 GiB pack and runs its own CUDA startup).

use basalt_container::ModelFile;
use basalt_model_qwen4exp::{PackWeights, Qwen4CudaEngine};
use std::path::PathBuf;
use std::process::Command;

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

fn reference_exe() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BASALT_REFERENCE_EXE") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let default = PathBuf::from(r"F:\VibeCode\Granite-Ampere\bin\basalt.exe");
    default.is_file().then_some(default)
}

#[test]
#[ignore]
fn greedy_tokens_match_basalt_exe() {
    let (Some(pack), Some(exe)) = (pack_path(), reference_exe()) else {
        eprintln!("skipping reference parity: pack or basalt.exe absent");
        return;
    };
    let prompt = [1i64, 2, 3];
    let max_new = 4usize;

    // Reference C++ engine.
    let out = Command::new(&exe)
        .args([
            "--model",
            pack.to_str().unwrap(),
            "--tokens",
            "1,2,3",
            "--max-new",
            "4",
            "--max-context",
            "64",
            "--greedy",
            "--spec",
            "2",
            "--prefill",
            "512",
            "--drafter",
            "mtp",
            "--expert-cache",
            "1024",
        ])
        .output()
        .expect("run reference basalt.exe");
    assert!(out.status.success(), "reference failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("output"))
        .expect("reference output line");
    let reference: Vec<i64> = line
        .split_once(':')
        .unwrap()
        .1
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();

    // Rust CUDA engine, greedy.
    let mf = ModelFile::open(&pack).unwrap();
    let pw = PackWeights::open(&mf).unwrap();
    let mut engine = Qwen4CudaEngine::new(pw, 64).unwrap();
    let mut logits = Vec::new();
    for &t in &prompt {
        logits = engine.forward_token(t).unwrap();
    }
    let mut ours = Vec::new();
    for step in 0..max_new {
        let (best, _) = logits
            .iter()
            .copied()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |acc, cur| {
                if cur.1 > acc.1 { cur } else { acc }
            });
        ours.push(best as i64);
        if step + 1 < max_new {
            logits = engine.forward_token(best as i64).unwrap();
        }
    }
    assert_eq!(ours, reference, "greedy output tokens differ from basalt.exe");
}
