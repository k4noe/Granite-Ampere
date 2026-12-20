use basalt_model_inkling2::Inkling2CudaEngine;
use std::path::PathBuf;

fn pack() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BASALT_INKLING2_PACK") {
        let pb = PathBuf::from(&p);
        return pb.exists().then_some(pb);
    }
    let p = PathBuf::from(r"C:\AI\Model\basalt\Inkling-2-Mini-Basalt\Inkling-2-Mini-NVFP4-MX8.basalt");
    p.exists().then_some(p)
}

#[test]
#[ignore]
fn inkling2_real_greedy() {
    let Some(path) = pack() else { eprintln!("skip: no inkling2 pack"); return; };
    let mut eng = Inkling2CudaEngine::open(&path, 8192).expect("open engine");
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
        let t0 = std::time::Instant::now();
        let logits = eng.forward_token(tok).unwrap_or_else(|e| panic!("step {step}: {e}"));
        let next = argmax(&logits);
        let mut top: Vec<(usize,f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        eprintln!("step {step} {:.1}ms top5 {:?}", t0.elapsed().as_secs_f64()*1000.0, &top[..5]);
        out.push(next);
        tok = next;
        eprintln!("stats {:?}", eng.stats());
    }
    eprintln!("inkling2 tokens: {:?}", out);
    assert_eq!(out, vec![220, 146971, 12, 68128]);
}

