//! SM86 CUDA engine on the real Qwen4-35B-A3B NVFP4 pack.
//!
//! Skips when the pack or a CUDA device is unavailable. Set `BASALT_QWEN4_PACK` to override the
//! pack path and `BASALT_RUST_EXPERT_VRAM_MB` to bound the expert cache on smaller cards.

use basalt_container::ModelFile;
use basalt_model_qwen4exp::{PackWeights, Qwen4CudaEngine};
use std::path::PathBuf;
use std::time::Instant;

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

#[test]
fn cuda_qwen4_forward_runs_and_is_deterministic() {
    let Some(path) = pack_path() else {
        eprintln!("skipping CUDA engine test: no Qwen4 pack");
        return;
    };
    if basalt_cuda::Device::new().is_err() {
        eprintln!("skipping CUDA engine test: no CUDA device/driver");
        return;
    }
    let mf = ModelFile::open(&path).expect("open pack");
    let pw = PackWeights::open(&mf).expect("weight view");
    let t0 = Instant::now();
    let mut engine = Qwen4CudaEngine::new(pw, 64).expect("create CUDA engine");
    eprintln!("engine loaded in {:.2}s, device={}", t0.elapsed().as_secs_f32(), engine.device().name());

    let t1 = Instant::now();
    let logits = engine.forward_token(1).expect("forward token 1");
    eprintln!("token 1 forward in {:.3}s, logits {}", t1.elapsed().as_secs_f32(), logits.len());
    assert_eq!(logits.len(), 248320);
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("top5 after token 1: {:?}", &top[..5]);
    // basalt.exe --tokens 1 --max-new 1 --greedy prints output 198 for the real pack.
    assert_eq!(top[0].0, 198, "greedy token after prompt token 1 matches basalt.exe");
    for (l, ids, ws) in engine.last_routing().iter().take(4) {
        eprintln!("ours routing {l}: {ids:?} w0={}", ws.first().copied().unwrap_or(0.0));
    }
    let (r, mix) = engine.last_dumps();
    let rms = |v: &[f32]| (v.iter().map(|x| x*x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!("ours R rms={} first={:?}", rms(&r), &r[..4]);
    eprintln!("ours mixed rms={} first={:?}", rms(&mix), &mix[..4]);

    let logits2 = engine.forward_token(2).expect("forward token 2");
    assert_eq!(logits2.len(), 248320);
    assert!(logits2.iter().all(|v| v.is_finite()));
    let mut top2: Vec<(usize, f32)> = logits2.iter().copied().enumerate().collect();
    top2.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("top5 after token 2: {:?}", &top2[..5]);
    // basalt.exe --tokens 1,2 --max-new 1 --greedy prints output 16 for the real pack.
    assert_eq!(top2[0].0, 16, "greedy token after prompt tokens 1,2 matches basalt.exe");
    eprintln!("expert cache stats: {:?}", engine.stats());
    assert_ne!(logits, logits2);

    // Snapshot after token 1; token 2 twice (once directly, once after restoring the snapshot) is identical.
    engine.reset().expect("reset");
    let first = engine.forward_token(1).expect("forward token 1");
    let snap = engine.snapshot().expect("snapshot conversation state");
    assert!(snap.bytes() > 0);
    let second = engine.forward_token(2).expect("forward token 2");
    engine.restore(&snap).expect("restore conversation state");
    let second_again = engine.forward_token(2).expect("forward token 2 after restore");
    assert_eq!(second, second_again, "snapshot restore reproduces the next-token logits");
    assert_eq!(first, logits, "token 1 logits unchanged across engine cycles");

    // Reset restores the initial state: token 1 gives the same logits again.
    engine.reset().expect("reset");
    let again = engine.forward_token(1).expect("forward token 1 after reset");
    assert_eq!(logits, again);
}


