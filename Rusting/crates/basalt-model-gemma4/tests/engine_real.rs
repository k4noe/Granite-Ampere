use basalt_model_gemma4::Gemma4CudaEngine;
use std::path::PathBuf;

fn pack() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BASALT_GEMMA4_PACK") {
        let pb = PathBuf::from(&p); return pb.exists().then_some(pb);
    }
    let p = PathBuf::from(r"C:\AI\Model\basalt\Gemma-4-Basalt\Gemma-4-26B-A4B-it-NVFP4-F8.basalt");
    p.exists().then_some(p)
}

#[test]
#[ignore]
fn gemma4_real_greedy() {
    let Some(path) = pack() else { eprintln!("skip: no gemma4 pack"); return; };
    let mut eng = Gemma4CudaEngine::open(&path, 8192).expect("open engine");
    eprintln!("loaded {}", eng.device().name());
    let argmax = |v: &[f32]| -> i64 {
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, &x) in v.iter().enumerate() {
            if x > best.1 { best = (i, x); }
        }
        best.0 as i64
    };
    let mut tok = 2i64;
    let mut out = Vec::new();
    for step in 0..4 {
        let logits = eng.forward_token(tok).unwrap_or_else(|e| panic!("step {step}: {e}"));
        { let mut top: Vec<(usize,f32)> = logits.iter().copied().enumerate().collect(); top.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0))); eprintln!("step {step} top5: {:?}", &top[..5]); }
        let next = argmax(&logits);
        out.push(next);
        tok = next;
    }
    eprintln!("gemma4 tokens: {:?}", out);
    // The C++ prompt path on this pack produces the same token ids (its decode path can flip\n    // the close position-1 logits under CPU-expert timing).\n    assert_eq!(out, vec![1852, 236786, 17993, 1852]);
}



